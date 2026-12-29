#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vhs {
struct Pulse {
    int type, sample;
    bool valid;
};

struct FieldSync {
    std::array<int, 8> boundaries{};
    bool first = false, found = false;
    double line0 = 0, hsync = 0, start_line = 0, next = 0, difference = 0;
};

// A vertical interval has four landmarks: start of equalization, start and
// end of vertical sync, and end of equalization. Measure both ends of a field.
inline FieldSync first_sync(const std::vector<Pulse>& pulses, double period, bool ntsc,
                            std::array<int, 2> lines, int equalizing, int previous,
                            double last_offset, double previous_sync, double difference,
                            int confidence, double fallback, int fallback_first, int fallback_conf) {
    if (!(period > 0)) throw std::invalid_argument("invalid horizontal period");
    FieldSync result;
    result.difference = difference;
    auto& marks = result.boundaries;
    marks.fill(-1);
    using Lengths = std::array<double, 4>;
    Lengths measured{-1, -1, -1, -1};
    int group = 0;
    for (std::size_t i = 1; i < pulses.size(); ++i) {
        const auto a = pulses[i - 1], b = pulses[i];
        if (!b.valid) continue;
        if (b.sample > pulses.front().sample + lines[0] * period) group = 4;
        const double spacing = std::round((double(b.sample) - a.sample) / period / 0.5) * 0.5;
        if (!a.type && b.type > 0) {
            marks[group] = b.sample;
            measured[group / 2] = spacing;
        } else if (a.type == 1 && b.type == 2) {
            marks[group + 1] = b.sample;
        } else if (a.type == 2 && b.type == 3) {
            marks[group + 2] = b.sample;
        } else if (a.type > 0 && !b.type) {
            marks[group + 3] = a.sample;
            measured[group / 2 + 1] = spacing;
        }
    }

    const Lengths first = ntsc ? Lengths{1, .5, .5, 1} : Lengths{.5, .5, 1, 1};
    const Lengths second = ntsc ? Lengths{.5, 1, 1, .5} : Lengths{1, 1, .5, .5};
    int first_votes = 0, second_votes = 0;
    for (int i = 0; i < 4; ++i) {
        first_votes += measured[i] == first[i];
        second_votes += measured[i] == second[i];
    }
    result.first = previous == -1 ? first_votes >= second_votes || fallback_first == 1 : !previous;
    if (fallback == -1 && previous_sync < 0) confidence = std::min(confidence, 50);
    const int strongest = 25 * std::max(first_votes, second_votes);
    if (strongest >= confidence && first_votes != second_votes) result.first = first_votes > second_votes;
    if (fallback_conf > strongest) result.first = fallback_first == 1;

    const auto& lengths = result.first ? first : second;
    const int current = lines[!result.first], prior = lines[result.first];
    std::array<double, 8> expected;
    for (int i : {0, 4}) {
        expected[i] = (i ? current : 0) + lengths[i / 2];
        expected[i + 1] = expected[i] + equalizing / 2.;
        expected[i + 2] = expected[i + 1] + equalizing / 2.;
        expected[i + 3] = expected[i + 2] + equalizing / 2. - .5;
    }
    result.start_line = expected[3] + lengths[1];

    // Compare pairs within each interval. When the two estimates agree,
    // also use the longer distances across the field.
    struct Estimate { double sum = 0, offset = 0; int count = 0; };
    auto add = [&](Estimate& estimate, int a, int b) {
        if (marks[a] == -1 || marks[b] == -1) return;
        const double observed = (double(marks[a]) - marks[b]) / period;
        const double distance = expected[a] - expected[b];
        if (observed >= distance + .5 || observed <= distance - .5) return;
        estimate.offset += observed - distance;
        estimate.sum += marks[b] + period * (result.start_line - expected[b]);
        ++estimate.count;
    };
    Estimate front, back, fit;
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j) {
            add(front, i, j);
            add(back, i + 4, j + 4);
        }
    const double a = front.count ? front.sum / front.count : 0;
    const double b = back.count ? back.sum / back.count : 0;
    if (front.count && back.count && a < b + .5 * period && a > b - .5 * period) {
        fit = {front.sum + back.sum, front.offset + back.offset, front.count + back.count};
        for (int i = 0; i < 4; ++i)
            for (int j = 4; j < 8; ++j) add(fit, i, j);
    } else if (fallback != -1) {
        fit = {fallback + period * result.start_line, 0, 1};
    } else if (front.count == 6 || (previous_sync <= 0 && front.count > back.count)) {
        fit = front;
    } else if (back.count == 6 || (previous_sync <= 0 && back.count > front.count)) {
        fit = back;
    }

    const double predicted = std::round((last_offset + (ntsc ? prior : current)
                                         + previous_sync / period) * period);
    const bool extrapolated = !fit.count;
    if (extrapolated) {
        if (previous_sync <= 0) return result;
        fit.sum = predicted;
        if (std::abs(difference) <= .5) fit.sum += period * difference;
        if (fit.sum <= 0) fit.sum = pulses.empty() ? 0 : pulses.front().sample;
        fit.count = 1;
    }
    result.found = true;
    result.hsync = std::round((fit.sum + fit.offset / fit.count) / fit.count);
    if (!extrapolated) result.difference = (result.hsync - predicted) / period;
    double offset = 0;
    int count = 0;
    for (const auto& pulse : pulses) {
        if (pulse.type || !pulse.valid) continue;
        const auto line = std::round((pulse.sample - result.hsync) / period + result.start_line);
        if (line > current) break;
        if (line >= result.start_line) {
            offset += result.hsync + period * (line - result.start_line) - pulse.sample;
            ++count;
        }
    }
    if (count) result.hsync -= offset / count;
    result.line0 = result.hsync - period * result.start_line;
    result.next = result.hsync + period * (expected[4] - result.start_line);
    return result;
}

inline double locate_lines(std::vector<double>& pulses, int reference, int line, double period,
                           double* output, std::size_t count) {
    std::sort(pulses.begin(), pulses.end());
    std::size_t begin = 0;
    double last = -1;
    for (std::size_t i = 0; i < count; ++i) {
        const double expected = reference + period * (double(i) - line);
        output[i] = expected;
        last = -1;
        double best = period / 1.5;
        // The last pulse is look-ahead only. On ties prefer the later pulse.
        for (auto j = begin; j + 1 < pulses.size(); ++j) {
            const double error = std::abs(pulses[j] - expected);
            if (error <= best) {
                best = error;
                last = pulses[j];
                begin = j + 1;
            }
            if (std::abs(pulses[j + 1] - expected) > error) break;
        }
        if (last != -1) output[i] = last;
    }
    return last;
}
} // namespace vhs
