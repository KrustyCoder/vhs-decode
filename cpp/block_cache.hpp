#pragma once

#include "workers.hpp"
#include <pybind11/numpy.h>
#include <cstring>

#include <array>
#include <cstdint>
#include <list>
#include <limits>
#include <unordered_map>

namespace vhs {
using namespace pybind11::literals;
using Sample = std::int64_t;

// Only the field reader changes the cache. Workers receive a snapshot of a
// raw buffer and publish to their own future, never to a reused cache slot.
class BlockCache {
    struct Block {
        py::object raw, demod;
        std::shared_future<py::object> pending;
        int batch_index = -1;
        std::list<Sample>::iterator position;
    };
    std::unordered_map<Sample, Block> blocks;
    std::list<Sample> recent;
    const Sample size, length, left, ahead;
    const std::size_t capacity;
    Workers workers;
    bool closed = false, reading = false;

    static Sample stride(Sample length, Sample cut, Sample end) {
        if (length <= 0 || cut < 0 || end < 0 || cut >= length || end >= length - cut)
            throw py::value_error("invalid RF block dimensions");
        return length - cut - end;
    }

    Block* load(const py::object& source, Sample number) {
        if (number > std::numeric_limits<Sample>::max() / size) return nullptr;
        auto found = blocks.find(number);
        if (found != blocks.end()) {
            recent.splice(recent.begin(), recent, found->second.position);
            return &found->second;
        }
        auto raw = source.attr("loader")(source.attr("infile"), number * size, length);
        if (raw.is_none() || py::len(raw) < static_cast<std::size_t>(length)) return nullptr;
        recent.push_front(number);
        auto& block = blocks[number];
        block.position = recent.begin();
        block.raw = std::move(raw);
        return &block;
    }

    // A batch shares a single completion, but each cache slot owns only its
    // own decoded block after consumption. Eviction cannot invalidate a job.
    void submit_batch(const py::object& backend, std::vector<Block*>& batch) {
        if (batch.empty()) return;
        py::list raw;
        for (auto block : batch) raw.append(block->raw);
        auto job = workers.submit([backend, raw] { return backend.attr("process")(raw); }).share();
        for (std::size_t i = 0; i < batch.size(); ++i) {
            batch[i]->pending = job;
            batch[i]->batch_index = int(i);
        }
        batch.clear();
    }

    void enqueue(const py::object& source, Block& block, const py::object& backend,
                 std::size_t batch_size, std::vector<Block*>& batch) {
        if (block.demod || block.pending.valid()) return;
        if (source.attr("_gnrc_afe").cast<bool>()) {
            source.attr("zmqsend").attr("send")(block.raw);
            block.raw = source.attr("zmqreceive").attr("receive")(block.raw.attr("size"));
        }
        if (!backend.is_none()) {
            batch.push_back(&block);
            if (batch.size() == batch_size) submit_batch(backend, batch);
            return;
        }
        py::object demod = source.attr("rf").attr("demodblock");
        block.pending = workers.submit([demod, raw = block.raw] {
            return demod("data"_a = raw, "fftdata"_a = py::none(),
                         "mtf_level"_a = 0, "cut"_a = true);
        }).share();
    }

    static py::object take(Block& block) {
        auto pending = std::move(block.pending);
        auto result = Workers::take(pending);
        if (block.batch_index < 0) return result;
        return result[py::int_(block.batch_index)];
    }

    void prune() {
        while (blocks.size() > capacity) {
            blocks.erase(recent.back());
            recent.pop_back();
        }
    }

    // Concatenate structured NumPy records bytewise. A normal concatenate
    // copies each component separately and dominates the cache hit path.
    static py::object join(const py::list& parts) {
        if (parts.empty()) return py::none();
        auto first = parts[0].cast<py::array>();
        if (first.ndim() != 1 || !first.itemsize() || !first.dtype().has_fields())
            return py::module_::import("numpy").attr("concatenate")(parts);
        py::ssize_t total = 0;
        std::vector<py::array> arrays;
        for (auto value : parts) {
            auto a = py::cast<py::array>(value);
            if (a.ndim() != 1 || !(a.flags() & py::array::c_style) ||
                !a.dtype().equal(first.dtype()) || a.dtype().attr("hasobject").cast<bool>())
                return py::module_::import("numpy").attr("concatenate")(parts);
            if (a.size() > std::numeric_limits<py::ssize_t>::max() / first.itemsize() - total)
                throw py::value_error("RF output too large");
            total += a.size();
            arrays.push_back(std::move(a));
        }
        py::array out(first.dtype(), py::array::ShapeContainer{total});
        auto* dst = static_cast<char*>(out.mutable_data());
        {
            py::gil_scoped_release release;
            for (const auto& a : arrays) {
                std::memcpy(dst, a.data(), a.nbytes());
                dst += a.nbytes();
            }
        }
        return out;
    }

public:
    BlockCache(Sample blocklen, Sample cut, Sample cut_end, Sample field_samples,
               int cachesize, int threads)
        : size(stride(blocklen, cut, cut_end)), length(blocklen), left(cut),
          ahead(field_samples > 0 && field_samples <= (std::numeric_limits<Sample>::max() - 4) / 4
                    ? field_samples * 4 / size + 4 : 0),
          capacity(cachesize), workers(threads) {
        if (cachesize <= 0 || !ahead)
            throw py::value_error("invalid RF cache dimensions");
    }

    Sample blocksize() const { return size; }

    void flush() {
        BusyGuard guard(reading);
        for (auto& entry : blocks) {
            auto& block = entry.second;
            if (block.pending.valid()) take(block);
            block.demod = py::object();
        }
    }

    py::object read(const py::object& source, Sample begin, Sample count, bool redo, bool raw) {
        if (closed) throw std::runtime_error("RF cache is closed");
        constexpr Sample limit = std::numeric_limits<Sample>::max();
        if (begin < 0 || count < 0 || count >= limit - begin - Sample(capacity))
            throw py::value_error("invalid RF range");
        if (redo) flush();
        BusyGuard guard(reading);

        py::object backend = source.attr("vulkan_rf");
        const auto batch_size = backend.is_none() ? 1 : backend.attr("batch_size").cast<std::size_t>();
        std::vector<Block*> batch;
        // Inclusive last block is intentional, including an exact end boundary.
        const auto start = begin / size, last = (begin + count) / size;
        for (Sample b = start; b <= last; ++b) {
            Block* block = load(source, b);
            if (!block) {
                prune();
                return py::none();
            }
            if (!raw) enqueue(source, *block, backend, batch_size, batch);
        }

        submit_batch(backend, batch);

        static constexpr std::array<const char*, 5> names{"input", "video", "audio", "efm", "rfhpf"};
        std::array<py::list, names.size()> parts;
        for (Sample b = start; b <= last; ++b) {
            auto& block = blocks.at(b);
            if (raw) {
                const Sample lo = b == start ? begin % size : 0;
                const Sample hi = b == last ? (begin + count) % size : size;
                parts[0].append(block.raw[py::slice(lo, hi, 1)]);
                continue;
            }
            if (!block.demod) block.demod = take(block);
            auto result = block.demod.cast<py::dict>();
            for (std::size_t k = 0; k < names.size(); ++k) {
                if (result.contains(names[k])) parts[k].append(result[names[k]]);
                else if (k == 0) parts[0].append(block.raw[py::slice(left, left + size, 1)]);
            }
        }
        prune();
        if (raw) return join(parts[0]);
        py::dict output;
        for (std::size_t k = 0; k < names.size(); ++k) output[names[k]] = join(parts[k]);
        if (!output["audio"].is_none()) {
            output["audio_phase1"] = output["audio"];
            output["audio"] = source.attr("rf").attr("audio_phase2")(output["audio"]);
        }
        output["startloc"] = start * size;
        // Never evict a just-requested block to make room for a speculative one.
        const auto budget = std::max<Sample>(0, Sample(capacity) - (last - start + 1));
        for (Sample i = 1; i < ahead && i <= budget; ++i) {
            Block* block = load(source, last + i);
            if (!block) break;
            enqueue(source, *block, backend, batch_size, batch);
        }
        submit_batch(backend, batch);
        prune();
        return output;
    }

    void close() {
        if (closed) return;
        if (reading) throw std::runtime_error("cannot close a busy RF cache");
        closed = true;
        workers.close();
        blocks.clear();
        recent.clear();
    }
};
} // namespace vhs
