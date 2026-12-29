#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace py = pybind11;
using namespace pybind11::literals;
using Index = py::ssize_t;

namespace {
struct Burst {
    Index line;
    int rotation;
    double correction, phase, frequency, dc;
};

std::vector<Burst> measurements(const py::iterable& sequence) {
    std::vector<Burst> bursts;
    for (auto item : sequence) {
        bursts.push_back({item.attr("line_number").cast<Index>(),
                          item.attr("phase_rotation").cast<int>(),
                          item.attr("phase_correction").cast<double>(),
                          item.attr("phase_deg").cast<double>(),
                          item.attr("frequency").cast<double>(),
                          item.attr("dc").cast<double>()});
    }
    return bursts;
}

// The decoder performs burst lock before PAL's output line offset is known.
// A burst preceding the output field must never wrap into its last row.
template<class T> using Samples = py::array_t<T, 0>;

template<class T>
void mix(Samples<T> input, Samples<float> output, Index offset, Index width,
         const py::iterable& sequence, Samples<float> waves) {
    auto x = input.template unchecked<1>();
    auto y = output.mutable_unchecked<1>();
    auto carrier = waves.unchecked<2>();
    const Index n = x.shape(0);
    if (width <= 0 || offset < 0 || y.shape(0) != n ||
        carrier.shape(0) != 4 || carrier.shape(1) < n)
        throw py::value_error("invalid chroma field or heterodyne dimensions");
    const auto bursts = measurements(sequence);
    py::gil_scoped_release release;
    for (const auto& b : bursts) {
        if (b.line < offset || b.line - offset >= n / width) continue;
        const Index start = (b.line - offset) * width;
        const int phase = (b.rotation % 4 + 4) % 4;
        if (b.correction == 0) {
            for (Index i = start; i < start + width; ++i)
                y(i) = x(i) * carrier(phase, i);
        } else {
            const double c = std::cos(b.correction), s = std::sin(b.correction);
            for (Index i = start; i < start + width; ++i)
                y(i) = x(i) * (carrier(phase, i) * c + carrier((phase + 1) % 4, i) * s);
        }
    }
}

template<class T>
void compensate(Samples<T> data, Index offset, Index width, const py::iterable& sequence,
                double carrier, double fsc, double even, double odd) {
    auto x = data.template mutable_unchecked<1>();
    if (width <= 0 || offset < 0 || fsc <= 0)
        throw py::value_error("invalid chroma phase parameters");
    const auto bursts = measurements(sequence);
    py::gil_scoped_release release;
    constexpr double pi = 3.14159265358979323846;
    constexpr double rad = pi / 180.;
    const double nominal = pi / 2 * (1. + carrier / fsc);
    const double step = (pi / 2) / (fsc * width);
    for (std::size_t j = 0; j < bursts.size(); ++j) {
        const auto& b = bursts[j];
        if (b.line < offset || b.line - offset >= x.shape(0) / width) continue;
        const Index start = (b.line - offset) * width;
        const double current = (b.frequency / fsc) * carrier;
        const double next = j + 1 < bursts.size() ? (bursts[j + 1].frequency / fsc) * carrier : current;
        const double target = (b.line % 2 ? odd : even) * rad;
        const double origin = nominal * start + (b.rotation * (pi / 2) + target + b.phase * rad);
        // Integrate a linear frequency ramp between successive bursts.
        const double alpha = (pi / 2) * (1. + current / fsc);
        const double beta = .5 * ((next - current) * step);
        for (Index k = 0; k < width; ++k) {
            const double angle = origin + alpha * k + beta * (double(k) * k);
            x(start + k) = x(start + k) * -std::cos(angle) - b.dc;
        }
    }
}

template<class T>
Samples<T> deemphasize(Samples<T> data, Index, Index lines, Index width,
                       std::array<Index, 2> area) {
    auto x = data.template mutable_unchecked<1>();
    if (width <= 0 || lines < 0 || lines > x.shape(0) / width || area[1] < 0 || area[1] > width)
        throw py::value_error("invalid burst area or field dimensions");
    {
        py::gil_scoped_release release;
        for (Index row = 0; row < lines; ++row)
            for (Index k = area[1] + 4; k < width; ++k)
                x(row * width + k) *= 2;
    }
    return data;
}

template<class T>
void bind(py::module_& m) {
    m.def("upconvert_chroma", &mix<T>, "chroma"_a.noconvert(), "uphet"_a.noconvert(),
          "lineoffset"_a, "outwidth"_a, "phase_rotation_sequence"_a, "chroma_heterodyne"_a);
    m.def("upconvert_chroma_phase_comp", &compensate<T>, "chroma"_a.noconvert(), "lineoffset"_a,
          "outwidth"_a, "phase_rotation_sequence"_a, "color_under_carrier_fs"_a, "fsc"_a,
          "target_phase_even"_a, "target_phase_odd"_a);
    m.def("burst_deemphasis", &deemphasize<T>, "chroma"_a.noconvert(), "lineoffset"_a,
          "linesout"_a, "outwidth"_a, "burstarea"_a);
}
} // namespace

PYBIND11_MODULE(_chroma, m) {
    bind<float>(m);
    bind<double>(m);
}
