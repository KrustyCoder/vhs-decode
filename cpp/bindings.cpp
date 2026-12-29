#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "angles.hpp"
#include "demod.hpp"
#include "filter.hpp"
#include "video.hpp"
#include "resample.hpp"
#include "sync.hpp"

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

template<class T>
void video_functions(py::module_& m) {
    using Signal = py::array_t<T, 0>;
    m.def("smooth_spikes", [](Signal data, double limit) {
        auto x = data.template mutable_unchecked<1>();
        {
            py::gil_scoped_release release;
            // Each replacement uses the already filtered left neighbour.
            for (Index i = 1; i + 1 < x.shape(0); ++i)
                if (x(i) > limit) x(i) = (x(i - 1) + x(i + 1)) / 2;
        }
        return data;
    }, "demod"_a.noconvert(), "max_value"_a);

    m.def("shift_chroma_and_remove_dc", [](Signal data, Index move) {
        auto x = data.template mutable_unchecked<1>();
        py::gil_scoped_release release;
        vhs::shift_dc(x, x.shape(0), move);
    }, "out_chroma"_a.noconvert(), "move"_a);

    auto add_comb = [&](const char* name, vhs::Comb mode) {
        m.def(name, [mode](Signal data, Index width, T limit) {
            auto x = data.template mutable_unchecked<1>();
            {
                py::gil_scoped_release release;
                vhs::comb<T>(x, x.shape(0), width, mode, limit);
            }
            return data;
        }, "data"_a.noconvert(), "line_len"_a, "limit"_a = 0);
    };
    add_comb("y_comb", vhs::Comb::Luma);
    add_comb("comb_c_pal", vhs::Comb::Pal);
    add_comb("comb_c_ntsc", vhs::Comb::Ntsc);

    m.def("find_dropouts_rf", [](Signal data, Index start, Index end,
                                 double threshold, double hysteresis, Index merge) {
        auto x = data.template unchecked<1>();
        if (start < 0 || end > x.shape(0)) throw py::value_error("invalid dropout window");
        py::gil_scoped_release release;
        return vhs::dropouts(x, start, end, threshold, threshold * hysteresis, merge);
    }, "env"_a.noconvert(), "start_rf"_a, "end_rf"_a, "threshold"_a, "hysteresis"_a,
       "merge_threshold"_a);

    m.def("chroma_to_u16", [](Signal data) {
        auto x = data.template unchecked<1>();
        Array<std::uint16_t> out(x.shape(0));
        auto* y = out.mutable_data();
        {
            py::gil_scoped_release release;
            // Out-of-range float-to-uint16 conversions in the pinned Numba
            // build differ between vector blocks and the final scalar samples.
            // Emulate them explicitly, avoiding undefined C++ narrowing.
            const Index n = x.shape(0);
            const Index float_end = n - n % 8;
            const Index double_end = n - n % 16;
            const Index short_end = n - n % 4;
            for (Index i = 0; i < n; ++i) {
                const double value = x(i) + 32767.;
                if (value >= 0 && value < 65536) {
                    y[i] = static_cast<std::uint16_t>(value);
                } else if (sizeof(T) == sizeof(float) && i < float_end && value <= -1) {
                    y[i] = 65535;
                } else if (sizeof(T) == sizeof(double) && i >= double_end && i < short_end) {
                    y[i] = value >= 65536 ? 65535 : 0;
                } else {
                    y[i] = std::isfinite(value) ? static_cast<int>(std::fmod(value, 65536.)) : 0;
                }
            }
        }
        return out;
    }, "chroma"_a.noconvert());

    m.def("hz_to_output_array", [](Signal input, double ire0, double hz_ire,
                                   double zero, double sync, double out_scale) {
        auto x = input.template unchecked<1>();
        if (hz_ire == 0) throw py::value_error("zero Hz per IRE");
        const double reciprocal = 1.0 / hz_ire;
        const double offset = std::fma(-sync, out_scale, zero + 0.5);
        Array<std::uint16_t> out(x.shape(0));
        auto* y = out.mutable_data();
        {
            py::gil_scoped_release release;
            for (Index i = 0; i < x.shape(0); ++i)
                y[i] = std::max(0., std::min(65535., std::fma((x(i) - ire0) * out_scale, reciprocal, offset)));
        }
        return out;
    }, "input"_a.noconvert(), "ire0"_a, "hz_ire"_a, "outputZero"_a, "vsync_ire"_a,
       "out_scale"_a);
}

void scale_field(const py::array_t<float, py::array::c_style | py::array::forcecast>& data,
                 Array<float> output, const Array<double>& positions, const Array<double>& wow,
                 const Array<float>& lut, Index line_offset, Index width,
                 double smoothing, double threshold, double shift) {
    const auto n = length(wow), count = length(output);
    if (data.ndim() != 1 || length(positions) != n || lut.ndim() != 2 ||
        lut.shape(0) != 65537 || lut.shape(1) != 16 || width <= 0 ||
        line_offset < -1 || n < count || line_offset >= (n - count) / width)
        throw py::value_error("invalid field dimensions or sinc table");
    auto* out = output.mutable_data();
    py::gil_scoped_release release;
    vhs::resample(data.data(), data.size(), out, count, positions.data(), wow.data(), n,
                  lut.data(), (line_offset + 1) * width, smoothing * width, threshold, shift);
}

py::tuple get_pulses(const Array<double>& data, double width, double porch_width, double line,
                     double transition, double sync, double blank, double tolerance, Index min_grid) {
    const Index n = length(data);
    vhs::PulseSet set;
    {
        py::gil_scoped_release release;
        set = vhs::pulses(data.data(), n, width, porch_width, line, transition, sync, blank,
                          tolerance, min_grid);
    }
    const auto count = static_cast<Index>(set.rows.size());
    Array<double> rows({count, Index(5)});
    for (Index i = 0; i < count; ++i)
        std::copy_n(set.rows[i].begin(), 5, rows.mutable_data(i, 0));
    return py::make_tuple(rows, set.sync, set.porch);
}

PYBIND11_MODULE(_native, m) {
    m.def("scale_field", &scale_field, "buf"_a, "dsout"_a.noconvert(),
          "interpolated_pixel_locs"_a, "wowfactors"_a, "sinc_lut"_a,
          "lineoffset"_a, "outwidth"_a, "wow_level_adjust_smoothing"_a = 0.,
          "level_adjust_threshold"_a = 15., "shift"_a = 0.);
    m.def("get_pulses", &get_pulses, "filtered_demod"_a, "hsync_len"_a,
          "back_porch_len"_a, "line_len"_a, "approx_transition"_a, "sync_tip_est"_a,
          "blanking_est"_a, "sync_spacing_tolerance"_a = 0.15, "min_grid_length"_a = 8);
    video_functions<float>(m);
    video_functions<double>(m);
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
