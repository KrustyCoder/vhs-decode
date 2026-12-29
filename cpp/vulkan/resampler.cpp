#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <mutex>

#include "../resample.hpp"
#include "compute.hpp"

namespace py = pybind11;
using namespace pybind11::literals;
template<class T> using Array = py::array_t<T, py::array::c_style>;
using Index = py::ssize_t;

namespace vhs {
class Resampler {
    Compute gpu;
    bool verify;
    std::mutex mutex;
    py::object uploaded;

public:
    Resampler(const std::string& match, bool verify) : gpu(match), verify(verify) {}
    std::string name() const { return gpu.name(); }

    void scale_field(const py::array_t<float, py::array::c_style | py::array::forcecast>& data,
                     Array<float> output, const Array<double>& positions, const Array<double>& wow,
                     const Array<float>& lut, Index line_offset, Index width,
                     double smoothing, double threshold, double shift) {
        const Index n = wow.size(), count = output.size();
        if (data.ndim() != 1 || positions.ndim() != 1 || wow.ndim() != 1 || output.ndim() != 1 ||
            positions.size() != n || lut.ndim() != 2 || lut.shape(0) != 65537 ||
            lut.shape(1) != 16 || width <= 0 || line_offset < -1 || n < count ||
            line_offset >= (n - count) / width)
            throw py::value_error("invalid field dimensions or sinc table");
        if (!count) return;
        if (data.size() < 9) throw py::index_error("sinc window exceeds input");
        auto* out = output.mutable_data();
        // The lookahead thread can request burst resampling while the output
        // thread is still resampling the previous field. A Vulkan queue and
        // its mapped buffers have a single owner. Never wait holding the GIL.
        std::unique_lock<std::mutex> lock(mutex, std::defer_lock);
        {
            py::gil_scoped_release release;
            lock.lock();
        }

        // Retain the immutable decoder table. Mutable caller-supplied tables
        // must be uploaded each time, including after an in-place edit.
        const bool upload = lut.writeable() || !uploaded.is(lut);
        if (upload) uploaded = py::object();
        const auto offset = (line_offset + 1) * width;
        {
            py::gil_scoped_release release;
            auto* plan = gpu.prepare(data.size(), count, data.data(), upload ? lut.data() : nullptr);
            prepare_samples(data.size(), count, positions.data(), wow.data(), n,
                            offset, smoothing * width, threshold, shift,
                            [&](std::size_t i, std::size_t whole, std::size_t phase, double gain) {
                plan[i] = {uint32_t(whole), uint32_t(phase), gain};
            });
            const float* result = gpu.run(data.size(), count);
            if (verify) {
                std::vector<float> cpu(count);
                resample(data.data(), data.size(), cpu.data(), count, positions.data(), wow.data(),
                         n, lut.data(), offset, smoothing * width, threshold, shift);
                for (Index i = 0; i < count; ++i)
                    if (std::memcmp(&cpu[i], result + i, sizeof(float)))
                        throw std::runtime_error("Vulkan TBC differs from CPU at sample " +
                                                 std::to_string(i) + " on " + gpu.name());
            }
            std::memcpy(out, result, count * sizeof(float));
        }
        if (!lut.writeable()) uploaded = lut;
    }
};
} // namespace vhs

PYBIND11_MODULE(_vulkan, m) {
    py::class_<vhs::Resampler>(m, "Resampler")
        .def(py::init<const std::string&, bool>(), "device"_a = "", "verify"_a = false)
        .def_property_readonly("device", &vhs::Resampler::name)
        .def("scale_field", &vhs::Resampler::scale_field, "buf"_a, "dsout"_a.noconvert(),
             "interpolated_pixel_locs"_a, "wowfactors"_a, "sinc_lut"_a,
             "lineoffset"_a, "outwidth"_a, "wow_level_adjust_smoothing"_a = 0.,
             "level_adjust_threshold"_a = 15., "shift"_a = 0.);
}
