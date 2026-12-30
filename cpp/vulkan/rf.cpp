#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "device.hpp"
#include "fft.hpp"
#include "rf_spv.hpp"

#include <cmath>
#include <limits>
#include <mutex>

namespace py = pybind11;
using namespace pybind11::literals;
template<class T> using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;

namespace vhs {
class RF : public Dispatch {
    struct Pair { double real, imag; };
    struct Params { uint32_t stage, n, stride; float frequency; };
    static_assert(sizeof(Pair) == 16 && sizeof(Params) == 16);
    uint32_t n, batch, stride;
    float frequency;
    double chroma_scale = 0;
    std::unique_ptr<FFT> fft;
    std::mutex mutex;

    void transform(uint32_t slot, bool inverse) {
        fft->append(command, inverse, sizeof(Pair) * stride * slot);
        barrier();
    }

    void stage(uint32_t index) {
        dispatch(Params{index, n, stride, frequency}, stride / 64);
        barrier();
    }

public:
    RF(const std::string& match, const Matrix<double>& filters, uint32_t batch, float frequency)
        : Dispatch(match, vhs_rf, sizeof(vhs_rf)), batch(batch), frequency(frequency) {
        if (filters.ndim() != 2 || filters.shape(1) != 4 ||
            filters.shape(0) < 64 || filters.shape(0) > 65536 ||
            (filters.shape(0) & (filters.shape(0) - 1)) || !batch || batch > 32)
            throw py::value_error("Expected power-of-two RF length and 1 to 32 blocks");
        n = filters.shape(0);
        stride = n * batch;
        for (size_t i = 0; i < n; ++i) {
            double gain = filters.data()[4*i + 3];
            chroma_scale += gain * gain;
        }
        // Estimate RMS noise over two FFTs with uncorrelated stage errors,
        // weighted by the filter's RMS gain. Check a two-sigma interval.
        // This is a heuristic. Checked mode compares actual bytes.
        chroma_scale = 2 * std::numeric_limits<double>::epsilon() *
                       std::sqrt(2 * std::log2(n) * chroma_scale / n);
        const uint64_t bytes = 4 * sizeof(Pair) * stride;
        reserve({bytes, uint64_t(filters.nbytes()), 2 * sizeof(float) * stride, 0}, 5);
        std::memcpy(buffers[1].data(), filters.data(), filters.nbytes());
        fft = std::make_unique<FFT>(physical_device, *device, queue, *pool, *finished,
                                    buffers[0].descriptor().buffer, bytes, n, batch);
    }

    std::string device_name() const { return name(); }

    py::tuple process(const py::list& blocks, const py::function& envelope,
                      bool boost, bool chroma) {
        const auto rows = blocks.size();
        if (!rows || rows > batch) throw py::value_error("Invalid RF batch size");
        std::unique_lock<std::mutex> guard(mutex, std::defer_lock);
        {
            py::gil_scoped_release release;
            guard.lock();
        }
        auto* data = static_cast<Pair*>(buffers[0].data());
        std::vector<double> tolerance(rows);
        for (size_t r = 0; r < rows; ++r) {
            auto input = blocks[r].cast<Matrix<double>>();
            if (input.ndim() != 1 || input.size() != n)
                throw py::value_error("Invalid RF input length");
            double energy = 0;
            for (size_t i = 0; i < n; ++i) {
                double value = input.data()[i];
                data[r*n + i] = {value, 0};
                if (chroma) energy += value * value;
            }
            tolerance[r] = chroma_scale * std::sqrt(energy / n);
        }
        // A short final batch uses the same fixed-size plan. Padded blocks
        // never enter the cache or the CPU envelope and output stages.
        std::fill(data + rows*n, data + stride, Pair{});
        Matrix<float> raw({rows, size_t(n)});
        Matrix<double> filtered({rows, boost ? size_t(n) : 0});
        {
            py::gil_scoped_release release;
            begin();
            transform(0, false);
            stage(0);
            transform(1, true);
            if (boost) transform(0, true);
            if (chroma) transform(2, true);
            if (!boost) stage(2);
            finish();
            for (size_t i = 0; i < rows*n; ++i) {
                raw.mutable_data()[i] = float(data[stride + i].real);
                if (boost) filtered.mutable_data()[i] = data[i].real;
            }
        }

        // The recursive zero-phase filters retain their exact CPU state
        // order. The filtered spectrum stays on-device throughout this call.
        py::tuple correction = envelope(raw, filtered);
        if (correction.size() != 2) throw py::value_error("Invalid envelope response");
        Matrix<double> fm({rows, size_t(n)}), alternate({rows, size_t(n)});
        Matrix<float> color({rows, chroma ? size_t(n) : 0});
        py::array_t<bool> ambiguous(rows);
        if (boost) {
            auto high = correction[1].cast<Matrix<double>>();
            if (high.ndim() != 2 || high.shape(0) != py::ssize_t(rows) || high.shape(1) != n)
                throw py::value_error("Invalid boost dimensions");
            py::gil_scoped_release release;
            for (size_t i = 0; i < rows*n; ++i) data[i] = {high.data()[i], 0};
            std::fill(data + rows*n, data + stride, Pair{});
            begin();
            transform(0, false);
            stage(1);
            transform(1, true);
            stage(2);
            finish();
        }
        {
            py::gil_scoped_release release;
            auto* decoded = static_cast<const float*>(buffers[2].data());
            for (size_t i = 0; i < rows*n; ++i) {
                fm.mutable_data()[i] = decoded[2*i];
                alternate.mutable_data()[i] = decoded[2*i+1];
            }
            // A single float32 rounding change can affect the subsequent DC
            // correction. Flag the block before discarding the extra bits.
            for (size_t r = 0; r < rows; ++r) {
                bool near_boundary = false;
                if (chroma) {
                    const double error = tolerance[r];
                    for (size_t i = r*n; i < (r+1)*n; ++i) {
                        double sample = data[2*stride + i].real;
                        color.mutable_data()[i] = float(sample);
                        near_boundary |= float(sample - error) != float(sample + error);
                    }
                }
                ambiguous.mutable_data()[r] = near_boundary;
            }
        }
        return py::make_tuple(fm, alternate, color, correction[0], ambiguous);
    }
};
} // namespace vhs

PYBIND11_MODULE(_vulkan_rf, m) {
    py::class_<vhs::RF>(m, "RF")
        .def(py::init<const std::string&, const Matrix<double>&, uint32_t, float>())
        .def_property_readonly("device", &vhs::RF::device_name)
        .def("process", &vhs::RF::process, "blocks"_a, "envelope"_a, "boost"_a, "chroma"_a);
}
