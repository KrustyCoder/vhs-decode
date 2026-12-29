#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

// Preserve SciPy's exact initial conditions, padding and dtype promotion.
// Each filter owns its streaming state across successive blocks.
class Filter {
    py::object signal = py::module_::import("scipy.signal");
    py::array b, a;
    py::object state;
    int sample_rate;
public:
    Filter(py::array numerator, py::array denominator, py::object rate)
        : b(numerator), a(denominator), state(signal.attr("lfilter_zi")(b, a)), sample_rate(py::int_(rate).cast<int>()) {}

    int rate() const { return sample_rate; }

    py::object filtfilt(py::array data) const {
        return signal.attr("filtfilt")(b, a, data);
    }

    py::object lfilt(py::array data) {
        const auto result = signal.attr("lfilter")(b, a, data, "zi"_a = state).cast<py::tuple>();
        state = result[1];
        return result[0];
    }
};

PYBIND11_MODULE(linear_filter, m) {
    py::class_<Filter>(m, "FiltersClass")
        .def(py::init<py::array, py::array, py::object>(), "iir_b"_a, "iir_a"_a, "samp_rate"_a)
        .def("rate", &Filter::rate)
        .def("filtfilt", &Filter::filtfilt, "data"_a)
        .def("lfilt", &Filter::lfilt, "data"_a);
    m.def("chainfiltfilt_b", [](py::array data, py::list filters) {
        for (auto filter : filters) data = filter.attr("filtfilt")(data);
        return data;
    }, "data"_a, "filters"_a);
}
