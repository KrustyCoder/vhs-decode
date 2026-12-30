#pragma once

#include <pybind11/pybind11.h>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <vector>

namespace vhs {
namespace py = pybind11;
using Result = std::future<py::object>;

// All entry points run with the GIL, but a waiting consumer releases it.
// Reject reentrant calls during those waits before touching shared state.
struct BusyGuard {
    bool& busy;
    explicit BusyGuard(bool& flag) : busy(flag) {
        if (busy) throw std::runtime_error("decoder is busy");
        busy = true;
    }
    ~BusyGuard() { busy = false; }
};

// One consumer submits jobs and retires their results in capture order. The
// block and field queues are independent: a field may wait on block workers.
class Workers {
    using Job = std::packaged_task<py::object()>;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<Job> jobs;
    std::vector<std::thread> threads;
    bool stopping = false;

    void work() {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock, [&] { return stopping || !jobs.empty(); });
            if (jobs.empty()) return;
            auto job = std::move(jobs.front());
            jobs.pop_front();
            lock.unlock();

            // DSP callbacks may release the GIL themselves. Destroy their
            // captures while holding it, even when the consumer cancelled.
            py::gil_scoped_acquire acquire;
            job();
            job = Job{};
        }
    }

public:
    explicit Workers(int count) {
        if (count < 0) throw py::value_error("negative worker count");
        try {
            for (int i = 0; i < count; ++i) threads.emplace_back([this] { work(); });
        } catch (...) {
            close();
            throw;
        }
    }

    ~Workers() { close(); }

    template<class Callback>
    Result submit(Callback&& callback) {
        Job job(std::forward<Callback>(callback));
        auto result = job.get_future();
        if (stopping) throw std::runtime_error("decoder workers are closed");
        if (threads.empty()) {
            job();
        } else {
            {
                std::lock_guard<std::mutex> guard(mutex);
                jobs.push_back(std::move(job));
            }
            ready.notify_one();
        }
        return result;
    }

    template<class Future>
    static py::object take(Future& result) {
        if (result.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            py::gil_scoped_release release;
            result.wait();
        }
        // get() rethrows the callback's exception on the consumer thread.
        return result.get();
    }

    void close() {
        if (stopping) return;
        {
            std::lock_guard<std::mutex> guard(mutex);
            stopping = true;
        }
        ready.notify_all();
        if (!threads.empty()) {
            py::gil_scoped_release release;
            for (auto& thread : threads) thread.join();
        }
    }
};
} // namespace vhs
