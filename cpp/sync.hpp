#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace vhs {
using Index = std::ptrdiff_t;

struct PulseSet {
    double sync, porch;
    std::vector<std::array<double, 5>> rows;
};

inline double upper_median(std::vector<double> values) {
    auto mid = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), mid, values.end());
    return *mid;
}

// Keep the sample on the left of each transition. Incomplete pulses at
// either edge of the capture cannot provide a reliable width.
template<class Callback>
void crossings(const double* x, Index n, double threshold, Callback emit) {
    Index fall = -1;
    for (Index i = 0; i + 1 < n; ++i) {
        if (x[i] >= threshold && x[i + 1] < threshold) {
            fall = i;
        } else if (fall >= 0 && x[i] < threshold && x[i + 1] >= threshold) {
            emit(fall, i);
            fall = -1;
        }
    }
}

inline PulseSet pulses(const double* x, Index n, double width, double porch_width,
                       double line, double transition, double sync, double blank,
                       double tolerance, Index min_grid) {
    struct Candidate { Index fall; double tip, porch; };
    PulseSet result{sync, blank, {}};
    std::vector<Candidate> candidates;
    std::vector<double> levels;
    const auto window = [&](Index center, double fallback) {
        const auto first = std::max<Index>(0, center - 2);
        const auto last = std::min(n, center + 3);
        if (last <= first) return fallback;
        return upper_median(std::vector<double>(x + first, x + last));
    };
    crossings(x, n, (sync + blank) / 2, [&](Index fall, Index rise) {
        if (rise - fall <= width * 0.6 || rise - fall >= width * 1.4) return;
        const double tip = window((fall + rise) / 2, sync);
        candidates.push_back({fall, tip, window(rise + porch_width / 2, blank)});
        levels.push_back(tip);
    });
    if (levels.empty()) return result;

    // Reject level outliers before looking for recurrent pulse spacing.
    const double median = upper_median(levels);
    for (auto& level : levels) level = std::abs(level - median);
    const double mad = upper_median(levels);
    const double limit = 2.5 * (mad > 0 ? mad : 1);
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
        [&](const Candidate& c) { return std::abs(c.tip - median) > limit; }), candidates.end());

    const double stride = line * (1 + tolerance), jitter = line * 0.1;
    const auto aligned = [&](Index a, Index b) {
        const double distance = std::fmod(std::abs(a - b), stride);
        return distance < jitter || distance > stride - jitter;
    };
    std::vector<Index> grid;
    double tip_sum = 0, porch_sum = 0;
    for (const auto& c : candidates) {
        Index votes = 0;
        for (const auto& other : candidates)
            if (aligned(c.fall, other.fall) && ++votes >= min_grid) break;
        if (votes >= min_grid) {
            grid.push_back(c.fall);
            tip_sum += c.tip;
            porch_sum += c.porch;
        }
    }
    if (grid.empty()) return result;
    result.sync = tip_sum / grid.size();
    result.porch = porch_sum / grid.size();

    const double threshold = (result.sync + result.porch) / 2;
    std::vector<std::pair<Index, Index>> edges;
    std::vector<double> slopes;
    crossings(x, n, threshold, [&](Index fall, Index rise) {
        if (std::none_of(grid.begin(), grid.end(), [&](Index f) { return aligned(fall, f); }))
            return;
        edges.emplace_back(fall, rise);
        if (rise > 10 && rise < n - 10)
            slopes.push_back(std::abs(x[rise + 1] - x[rise - 1]));
    });
    if (!slopes.empty()) {
        const double range = std::max(1e-5, result.porch - result.sync);
        transition = 1.0 / std::max(0.1, upper_median(slopes) / range);
    }
    const auto position = [&](Index i) {
        const double a = x[i] - threshold, b = x[i + 1] - threshold;
        return i + (a != b ? a / (a - b) : 0.);
    };
    for (auto [fall, rise] : edges) {
        const double start = position(fall), end = position(rise);
        if (end <= start) continue;
        const Index tip = start + (end - start) / 2, porch = end + porch_width / 2;
        result.rows.push_back({std::nearbyint(start), std::nearbyint(end - start),
                               transition * 2, tip < n ? x[tip] : result.sync,
                               porch >= 0 && porch < n ? x[porch] : result.porch});
    }
    return result;
}
} // namespace vhs
