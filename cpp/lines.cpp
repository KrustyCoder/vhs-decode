#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "lines.hpp"
#include "refine.hpp"

namespace py = pybind11;
using namespace pybind11::literals;
using Vector = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Flags = py::array_t<std::uint8_t, py::array::c_style>;

static double start(py::sequence p) {
    return p[1].attr("start").cast<double>();
}

static bool quality(py::sequence previous, py::sequence pulse, double line) {
    const int a = previous[0].cast<int>(), b = pulse[0].cast<int>();
    const double gap = (start(pulse) - start(previous)) / std::trunc(line);
    return gap >= (!a && !b ? .9 : .4) && gap <= (a > 0 && b > 0 ? .6 : 1.1);
}

static py::tuple first_sync(py::sequence input, double period, int ntsc,
                            std::array<int, 2> lines, int equalizing, int previous,
                            double last_offset, double previous_sync, double difference,
                            int confidence, double fallback, int fallback_first, int fallback_conf) {
    std::vector<vhs::Pulse> pulses;
    for (auto item : input) {
        auto p = py::cast<py::sequence>(item);
        pulses.push_back({p[0].cast<int>(), static_cast<int>(start(p)), p[2].cast<bool>()});
    }
    const auto fit = vhs::first_sync(pulses, period, ntsc, lines, equalizing, previous,
                                     last_offset, previous_sync, difference, confidence,
                                     fallback, fallback_first, fallback_conf);
    py::array_t<std::int32_t> marks(8);
    std::copy_n(fit.boundaries.begin(), 8, marks.mutable_data());
    const auto value = [&](double x) -> py::object {
        if (fit.found) return py::float_(x);
        return py::none();
    };
    // The old progressive-confidence test compares a multiple of 25 to 4,
    // so the progressive flag is always zero in this revision.
    return py::make_tuple(value(fit.line0), value(fit.hsync), fit.start_line, value(fit.next),
                          int(fit.first), 0, fit.difference, marks);
}

static py::tuple locate(py::sequence input, double reference, double line, double period,
                        double, int count, double) {
    if (count < 0) throw py::value_error("negative line count");
    std::vector<double> samples;
    for (auto item : input) samples.push_back(start(py::cast<py::sequence>(item)));
    Vector output(count);
    Flags bad(count);
    std::fill_n(bad.mutable_data(), count, 0);
    const double last = vhs::locate_lines(samples, int(reference), int(line), period,
                                          output.mutable_data(), count);
    return py::make_tuple(output, bad, last);
}

static Vector refine(py::object field, Flags bad, double threshold) {
    const auto rf = field.attr("rf");
    const auto ire = rf.attr("iretohz");
    const auto width = field.attr("usectoinpx")(rf.attr("SysParams")["hsyncPulseUS"]).cast<double>();
    const auto rate = rf.attr("freq").cast<float>();
    const bool pal = rf.attr("system").cast<std::string>() == "PAL";
    const bool disable = rf.attr("options").attr("disable_right_hsync").cast<bool>();
    const double low = ire(-65).cast<double>(), mid = ire(30).cast<double>(), high = ire(110).cast<double>();
    const Vector samples(field.attr("data")["video"]["demod_05"]);
    const Vector lines(field.attr("linelocs1"));
    if (samples.ndim() != 1 || lines.ndim() != 1 || bad.ndim() != 1 || bad.size() < lines.size())
        throw py::value_error("invalid hsync arrays");
    Vector out(lines.size());
    auto* flags = bad.mutable_data();
    {
        py::gil_scoped_release release;
        std::copy_n(lines.data(), lines.size(), out.mutable_data());
        vhs::SyncSignal signal(samples.data(), samples.size());
        signal.refine(out.mutable_data(), flags, lines.size(), threshold, int(width),
                      rate, pal, disable, low, mid, high);
    }
    return out;
}

PYBIND11_MODULE(sync, m) {
    m.def("pulse_qualitycheck", &quality, "prev_pulse"_a, "pulse"_a, "in_line_len"_a);
    m.def("get_first_hsync_loc", &first_sync, "validpulses"_a, "meanlinelen"_a,
          "is_ntsc"_a, "field_lines_in"_a, "num_eq_pulses"_a, "prev_first_field"_a,
          "last_field_offset_lines"_a, "prev_first_hsync_loc"_a, "prev_hsync_diff"_a,
          "field_order_confidence"_a, "fallback_line0loc"_a, "fallback_is_first_field"_a,
          "fallback_is_first_field_confidence"_a);
    m.def("valid_pulses_to_linelocs", &locate, "validpulses_in"_a, "reference_pulse"_a,
          "reference_line"_a, "meanlinelen"_a, "hsync_tolerance"_a, "proclines"_a,
          "gap_detection_threshold"_a);
    m.def("refine_linelocs_hsync", &refine, "field"_a, "linebad"_a.noconvert(),
          "hsync_threshold"_a);
}
