#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <vector>

namespace py = pybind11;
using namespace pybind11::literals;

namespace {
using Vector = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::ssize_t;

class Filter {
    std::vector<double> b, a, initial, state;
    int sample_rate;

    // Transposed direct form II. The order of the additions is significant
    // for the high-order narrow band filters used in chroma AFC.
    double step(double x, std::vector<double>& z) const {
        const double y = x * b.front() + z.front();
        for (std::size_t k = 1; k < z.size(); ++k)
            z[k - 1] = (z[k] + x * b[k]) - y * a[k];
        z.back() = x * b.back() - y * a.back();
        return y;
    }

    template<class Iterator>
    void pass(Iterator begin, Iterator end) const {
        auto z = initial;
        for (auto& v : z) v *= *begin;
        for (auto it = begin; it != end; ++it) *it = step(*it, z);
    }

public:
    Filter(Vector numerator, Vector denominator, py::object rate)
        : sample_rate(py::int_(rate).cast<int>()) {
        if (numerator.ndim() != 1 || denominator.ndim() != 1 || !numerator.size() ||
            !denominator.size() || denominator.data()[0] == 0)
            throw py::value_error("invalid IIR coefficients");
        // Preserve the reference linear solve at design time. All sample
        // processing below runs natively, with state local to each filter.
        const Vector zi = py::module_::import("scipy.signal")
                              .attr("lfilter_zi")(numerator, denominator).cast<Vector>();
        const auto count = std::max(numerator.size(), denominator.size());
        if (count < 2 || zi.size() != count - 1)
            throw py::value_error("invalid IIR initial state");
        initial.assign(zi.data(), zi.data() + zi.size());
        state = initial;
        a.resize(count);
        b.resize(count);
        const double scale = denominator.data()[0];
        for (Index i = 0; i < numerator.size(); ++i) b[i] = numerator.data()[i] / scale;
        for (Index i = 0; i < denominator.size(); ++i) a[i] = denominator.data()[i] / scale;
    }

    int rate() const { return sample_rate; }

    Vector filtfilt(const py::array& input) const {
        const bool single = input.dtype().is(py::dtype::of<float>());
        const Vector data(input);
        const Index n = data.size(), edge = 3 * static_cast<Index>(a.size());
        if (data.ndim() != 1 || n <= edge)
            throw py::value_error("input shorter than IIR padding");
        Vector output(n);
        {
            py::gil_scoped_release release;
            std::vector<double> work(n + 2 * edge);
            const auto* x = data.data();
            std::copy_n(x, n, work.begin() + edge);
            for (Index k = 1; k <= edge; ++k) {
                // SciPy reflects the input before promoting it to the
                // coefficient precision. Round the extension in that dtype.
                const double left = 2 * x[0] - x[k];
                const double right = 2 * x[n - 1] - x[n - 1 - k];
                work[edge - k] = single ? static_cast<float>(left) : left;
                work[edge + n - 1 + k] = single ? static_cast<float>(right) : right;
            }
            pass(work.begin(), work.end());
            pass(work.rbegin(), work.rend());
            std::copy_n(work.begin() + edge, n, output.mutable_data());
        }
        return output;
    }

    Vector lfilt(const Vector& data) {
        if (data.ndim() != 1) throw py::value_error("expected a signal vector");
        Vector output(data.size());
        // Keep the GIL for this stateful pass so two blocks cannot race.
        auto* out = output.mutable_data();
        for (Index i = 0; i < data.size(); ++i) out[i] = step(data.data()[i], state);
        return output;
    }
};
} // namespace

PYBIND11_MODULE(linear_filter, m) {
    py::class_<Filter>(m, "FiltersClass")
        .def(py::init<Vector, Vector, py::object>(), "iir_b"_a, "iir_a"_a, "samp_rate"_a)
        .def("rate", &Filter::rate)
        .def("filtfilt", &Filter::filtfilt, "data"_a)
        .def("lfilt", &Filter::lfilt, "data"_a);
    m.def("chainfiltfilt_b", [](py::array data, py::list filters) {
        for (auto filter : filters) data = filter.attr("filtfilt")(data);
        return data;
    }, "data"_a, "filters"_a);
}
