#include "block_cache.hpp"

namespace vhs {

// Take the snapshot on the consumer thread. Only serialization and disk I/O
// run in the background. While busy, leave unsent fields in FieldInfo until
// the next checkpoint. Never drain it when build_json has no valid header.
class MetadataWriter {
    py::object sink;
    Workers writer;
    Result pending;
    bool failed = false;

    void drain() {
        if (pending.valid()) {
            failed = true;
            Workers::take(pending);
            failed = false;
        }
    }

public:
    explicit MetadataWriter(const py::object& callback)
        : sink(callback), writer(callback.is_none() ? 0 : 1) {}

    void checkpoint(const py::object& d) {
        if (sink.is_none()) return;
        if (pending.valid() && pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return;
        drain();
        auto header = d.attr("build_json")();
        if (header.is_none()) return;
        auto fields = d.attr("fieldinfo").attr("read")();
        pending = writer.submit([write = sink, header, fields] { return write(header, fields); });
    }

    void finish(const py::object& d) {
        if (failed) return;
        drain();
        checkpoint(d);
        drain();
    }
};

// One field in flight. Only the consumer updates the field stack, advances
// the capture position and commits output. The shared LD field factory and
// tape-format callbacks still operate on the original Python field objects.
class TapePipeline {
    Workers worker;
    Result pending;
    bool closed = false, reading = false;

    void start(const py::object& decoder, const py::object& previous, bool init, bool redo) {
        // Burst lock must see the heterodyne from before the consumer starts
        // retuning chroma AFC, regardless of which thread runs first.
        decoder.attr("rf").attr("chroma_afc").attr("latchChromaHet")();
        py::object decode = decoder.attr("decodefield");
        py::object position = decoder.attr("fdoffset"), mtf = decoder.attr("mtf_level");
        pending = worker.submit([decode, position, mtf, previous, init, redo] {
            return decode(position, mtf, previous, init, redo);
        });
    }

    static void commit(const py::object& d, const py::object& field, const py::tuple& data) {
        if (d.attr("fname_out").is_none()) return;
        const bool first = py::bool_(field.attr("isFirstField"));
        if (!first && py::len(d.attr("fieldinfo")) == 0) return;

        py::tuple metadata = d.attr("buildmetadata")(field);
        const bool duplicate = py::bool_(metadata[1]), write = py::bool_(metadata[2]);
        py::dict last = d.attr("lastvalidfield");
        const py::bool_ current(first), other(!first);
        if (write)
            last[current] = py::make_tuple(field, metadata[0], data[0], data[1], data[2]);

        if (duplicate) {
            if (!last[other].is_none()) {
                d.attr("writeout")(last[other]);
                d.attr("writeout")(last[current]);
            }
        } else if (write) {
            d.attr("lastFieldWritten") = py::make_tuple(d.attr("fields_written"), field.attr("readloc"));
            d.attr("writeout")(last[current]);
        }
    }

public:
    explicit TapePipeline(int threads) : worker(threads ? 1 : 0) {}

    py::object readfield(const py::object& d, bool init) {
        if (closed) throw std::runtime_error("field pipeline is closed");
        BusyGuard guard(reading);
        py::list stack = d.attr("fieldstack");
        if (stack.size() >= 2) stack.attr("pop")();
        bool retried = false;
        for (;;) {
            if (PyErr_CheckSignals() < 0) throw py::error_already_set();
            if (d.attr("second_decode").is_none() && py::bool_(d.attr("fields_written")))
                d.attr("second_decode") = py::module_::import("time").attr("time")();

            if (!pending.valid()) start(d, py::none(), init, false);
            py::tuple decoded = Workers::take(pending);
            py::object field = decoded[0], offset = decoded[1];
            if (field.is_none()) {
                stack.insert(0, py::none());
                return py::none();
            }

            const bool valid = py::bool_(field.attr("valid"));
            py::object position = d.attr("fdoffset");
            d.attr("fdoffset") = position + offset;
            start(d, valid ? field : py::none(), init, false);
            if (!valid) continue;

            py::tuple data = field.attr("downscale")(
                "linesout"_a = d.attr("output_lines"), "final"_a = true,
                "audio"_a = d.attr("analog_audio"), "lastfieldwritten"_a = d.attr("lastFieldWritten"));
            d.attr("computeMetrics")(field, py::none(), "verbose"_a = true);
            bool redo = py::bool_(field.attr("needrerun"));
            if (py::bool_(d.attr("useAGC")) && py::bool_(field.attr("isFirstField")) &&
                field.attr("sync_confidence").cast<double>() > 80) {
                redo |= d.attr("_adjust_levels")(field).cast<bool>();
            }

            // Retire the speculative field before invalidating the cache.
            // A second retry would allow a bad level estimate to loop forever.
            if (redo && !retried && py::bool_(position)) {
                Workers::take(pending);
                d.attr("fdoffset") = position;
                start(d, stack[0], init, true);
                retried = true;
                continue;
            }

            stack.insert(0, field);
            commit(d, field, data);
            return field;
        }
    }

    void run(const py::object& d, Sample frames, const py::object& checkpoint,
             const py::object& write_snapshot) {
        MetadataWriter metadata(write_snapshot);
        try {
            while (d.attr("fields_written").cast<Sample>() / 2 < frames) {
                auto field = readfield(d, false);
                if (!field.is_none()) field.attr("prevfield") = py::none();
                const auto written = d.attr("fields_written").cast<Sample>();
                if (written < 100 || written % 500 == 0) {
                    metadata.checkpoint(d);
                    if (!checkpoint.is_none()) checkpoint();
                }
                if (field.is_none()) break;
            }
        } catch (...) {
            // Preserve a usable partial capture on cancellation or DSP failure.
            metadata.finish(d);
            throw;
        }
        metadata.finish(d);
    }

    void close() {
        if (closed) return;
        if (reading) throw std::runtime_error("cannot close a busy field pipeline");
        closed = true;
        worker.close();
        pending = Result{};
    }
};

PYBIND11_MODULE(_pipeline, m) {
    py::class_<BlockCache>(m, "BlockCache")
        .def(py::init<Sample, Sample, Sample, Sample, int, int>())
        .def_property_readonly("blocksize", &BlockCache::blocksize)
        .def("read", &BlockCache::read)
        .def("flush", &BlockCache::flush)
        .def("close", &BlockCache::close);
    py::class_<TapePipeline>(m, "TapePipeline")
        .def(py::init<int>())
        .def("readfield", &TapePipeline::readfield, "decoder"_a, "initphase"_a = false)
        .def("run", &TapePipeline::run, "decoder"_a, "frames"_a,
             "checkpoint"_a = py::none(), "write_snapshot"_a = py::none())
        .def("close", &TapePipeline::close);
}
} // namespace vhs
