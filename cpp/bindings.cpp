#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "angles.hpp"
#include "demod.hpp"
#include "filter.hpp"

namespace py = pybind11;
using namespace pybind11::literals;
using Complex = std::complex<double>;
using Index = py::ssize_t;

// In-place operations must never write to a temporary converted by pybind11.
template<class T> using Array = py::array_t<T, py::array::c_style>;

template<class T>
Index length(const Array<T>& a) {
    if (a.ndim() != 1) throw py::value_error("expected a one-dimensional array");
    return a.size();
}

template<class T>
Array<T> filter(Index count, const Array<double>& coefficients, const Array<T>& input) {
    const auto n = length(input);
    if (count < 1 || length(coefficients) % 6 || coefficients.size() / 6 != count)
        throw py::value_error("expected six coefficients per SOS section");
    Array<T> out(n);
    {
        py::gil_scoped_release release;
        vhs::filter(coefficients.data(), count, input.data(), n, out.mutable_data());
    }
    return out;
}

Array<double> hilbert(const Array<Complex>& input, float frequency) {
    const auto n = length(input);
    Array<double> out(n);
    {
        py::gil_scoped_release release;
        vhs::demodulate(input.data(), out.mutable_data(), n, frequency);
    }
    return out;
}

Array<double> replace(Array<double> signal, const Array<double>& alternative,
                      double limit, std::size_t before, std::size_t after) {
    const auto n = length(signal);
    if (length(alternative) != n) throw py::value_error("demod lengths differ");
    auto* data = signal.mutable_data();
    {
        py::gil_scoped_release release;
        vhs::replace_spikes(data, alternative.data(), n, limit, before, after);
    }
    return signal;
}

PYBIND11_MODULE(_native, m) {
    m.def("unwrap_hilbert", &hilbert, "input_array"_a, "freq"_a);
    m.def("replace_spikes", &replace, "demod"_a.noconvert(), "demod_diffed"_a,
          "max_value"_a, "replace_start"_a = 8, "replace_end"_a = 30);
    m.def("sosfiltfilt", &filter<double>, "order"_a, "sos_filter"_a, "input_array"_a);
    m.def("sosfiltfilt_f32", &filter<float>, "order"_a, "sos_filter"_a, "input_array"_a);
    m.def("complex_angle_py", [](const Array<Complex>& input) {
        Array<double> out(length(input));
        for (Index i = 0; i < input.size(); ++i)
            out.mutable_data()[i] = std::arg(input.data()[i]);
        return out;
    }, "input_array"_a);
    m.def("unwrap_angles", [](const Array<double>& input) {
        Array<double> out(length(input));
        std::copy_n(input.data(), input.size(), out.mutable_data());
        vhs::unwrap(out.mutable_data(), out.size());
        return out;
    }, "input_array"_a);
    m.def("diff_forward_in_place", [](py::array_t<double, 0> a) {
        auto x = a.mutable_unchecked<1>();
        for (Index i = x.shape(0) - 1; i > 0; --i) x(i) -= x(i - 1);
        if (x.shape(0)) x(0) = 0;
    }, "input_array"_a.noconvert());
    m.def("check_debug", [] {
#ifdef NDEBUG
        return false;
#else
        return true;
#endif
    });
}
