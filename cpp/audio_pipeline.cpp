#include <pybind11/pybind11.h>

#include <cstdint>
#include <map>

namespace {
namespace py = pybind11;
using Number = std::int64_t;

// multiprocessing.SimpleQueue releases the GIL inside its blocking read.
py::object receive(const py::object& queue) {
    for (;;) {
        try {
            return queue.attr("get")();
        } catch (py::error_already_set& error) {
            if (error.matches(PyExc_EOFError)) return py::none();
            if (!error.matches(PyExc_InterruptedError)) throw;
        }
    }
}

// SynchronizedValue only locks individual property accesses. Protect the
// complete update since the sorter runs in a separate process.
void increment(const py::object& counter, int delta) {
    auto lock = counter.attr("get_lock")();
    lock.attr("acquire")();
    try {
        counter.attr("value") = counter.attr("value").cast<double>() + delta;
    } catch (...) {
        lock.attr("release")();
        throw;
    }
    lock.attr("release")();
}

// Run off the GUI thread. The number of idle shared buffers bounds the
// amount of RF reading in flight. Each buffer stays on its own NUMA node.
bool dispatch(const py::object& idle, const py::list& queues, const py::object& count,
              const py::object& read_block, const py::object& progress) {
    for (Number index = 0;; ++index) {
        auto slot = receive(idle);
        if (slot.is_none()) return false;
        auto pair = slot.cast<py::tuple>();
        auto state = read_block(pair[0], pair[1], index);
        const auto node = state.attr("numa_node").cast<py::ssize_t>();
        if (node < 0 || node >= py::ssize_t(queues.size()))
            throw py::value_error("invalid decoder NUMA node");
        increment(count, 1);
        queues[node].attr("put")(state);
        progress();
        if (py::bool_(state.attr("is_last_block"))) return true;
    }
}

struct Stereo {
    py::object state, left, right;
};

// Release each decoder buffer immediately, even when waiting for a slow
// predecessor. Each channel's filters must see blocks in capture order.
void order_audio(const py::object& decoded, const py::object& idle, const py::object& count,
                 const py::object& post_idle, const py::object& left, const py::object& right,
                 const py::object& decoder_buffer, const py::object& post_buffer) {
    std::map<Number, Stereo> waiting;
    Number next = 0;
    for (;;) {
        auto state = receive(decoded);
        if (state.is_none()) return;
        auto number = state.attr("block_num").cast<Number>();
        if (number < next || waiting.count(number))
            throw py::value_error("repeated Hi-Fi block " + std::to_string(number));

        auto source = decoder_buffer(state);
        waiting.emplace(number, Stereo{state, source.attr("get_pre_left")().attr("copy")(),
                                      source.attr("get_pre_right")().attr("copy")()});
        source.attr("close")();
        idle.attr("put")(py::make_tuple(state.attr("name"), state.attr("numa_node")));
        increment(count, -1);

        while (!waiting.empty() && waiting.begin()->first == next) {
            auto slot = receive(post_idle);
            if (slot.is_none()) return;
            auto& block = waiting.begin()->second;
            block.state.attr("name") = slot.cast<py::tuple>()[0];
            auto dest = post_buffer(block.state);
            dest.attr("get_pre_left")()[py::ellipsis()] = block.left;
            dest.attr("get_pre_right")()[py::ellipsis()] = block.right;
            dest.attr("close")();
            left.attr("send")(py::make_tuple(block.state, 0));
            right.attr("send")(py::make_tuple(block.state, 1));
            if (py::bool_(block.state.attr("is_last_block"))) return;
            waiting.erase(waiting.begin());
            ++next;
        }
    }
}

void drain(const py::object& done, const py::object& output, const py::list& processes) {
    while (!done.attr("wait")(0.1).cast<bool>()) {
        if (!output.attr("is_alive")().cast<bool>())
            throw std::runtime_error("Hi-Fi encoder exited before completing output");
        for (auto process : processes) {
            if (!process.attr("is_alive")().cast<bool>())
                throw std::runtime_error("Hi-Fi decoder exited before completing output");
        }
    }
}

PYBIND11_MODULE(_audio_pipeline, m) {
    m.def("dispatch", &dispatch);
    m.def("order_audio", &order_audio);
    m.def("drain", &drain);
}
} // namespace
