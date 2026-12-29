#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>

namespace vhs {
class SyncSignal {
    const double* samples;
    int size;
    static constexpr double missing = std::numeric_limits<double>::quiet_NaN();

    int bound(double index) const {
        return static_cast<int>(std::clamp(std::round(index), 0., double(size)));
    }

    double mean(double start, double stop) const {
        const int a = bound(start), b = bound(stop);
        if (a >= b) return 0;
        return std::accumulate(samples + a, samples + b, 0.) / (b - a);
    }

    bool valid(double start, double stop, double low, double high) const {
        const int a = bound(start), b = bound(stop);
        if (a >= b) return false;
        for (int i = a; i < b; ++i)
            if (samples[i] < low || samples[i] > high) return false;
        return true;
    }

    double crossing(int start, double target, int count, bool rising_only = false) const {
        if (start < 0 || start >= size || size < 2) return missing;
        const int first = std::max(1, start);
        const bool rising = rising_only || samples[first] < target;
        if (rising ? samples[start] > target : samples[start] < target) return missing;
        for (int i = first; i < size && i - first <= count; ++i) {
            if (rising ? samples[i] < target : samples[i] > target) continue;
            const double a = samples[i - 1] - target, b = samples[i] - target;
            return i - 1 + (a != b ? -a / (b - a) : 0.);
        }
        return missing;
    }

public:
    SyncSignal(const double* data, int length) : samples(data), size(length) {}

    void refine(double* lines, std::uint8_t* bad, int count, double threshold,
                int width, float rate, bool pal, bool disable_right,
                double low, double porch_max, double high) const {
        const int us = static_cast<int>(rate);
        double previous = -1;
        for (int i = 0; i < count; ++i) {
            if (i >= (pal ? 1 : 3) && i <= 6) {
                bad[i] = 1;
                continue;
            }
            const double original = lines[i];
            if (!(original >= 0 && original < size)) {
                bad[i] = 1;
                continue;
            }
            const int start = static_cast<int>(std::round(original)) - us;
            const double left = crossing(start, threshold, 2 * us);
            if (!bad[i] && std::isfinite(left) &&
                valid(left - .75 * rate, left + 3.5 * rate, low, high)) {
                // In the reference c_max starts at NaN, so this path always
                // uses the preceding porch or a window before the first sync.
                const double porch = previous > 0 ? previous : mean(left - rate, left - rate / 2.);
                const double sync = mean(left + rate, left + rate * 2.5);
                const double edge = crossing(start, (porch + sync) / 2, 400);
                lines[i] = left;
                if (std::abs(edge - left) < rate / 2.) {
                    lines[i] = edge;
                    previous = porch;
                } else bad[i] = 1;
            } else bad[i] = 1;

            // A clean trailing edge can recover an unreliable leading edge.
            const int search = start + width - us;
            const double right = disable_right ? missing : crossing(search, threshold, width * 2, true);
            const double base = right - width;
            if (std::isfinite(right) && valid(base - .75 * rate, base + rate * 8, low, porch_max)) {
                const double porch = mean(base + width + rate, base + width + 2 * rate);
                const double sync = mean(base + rate, base + rate * 2.5);
                const double edge = crossing(search, (porch + sync) / 2, 400);
                const double estimated = base + 2.25 * (rate / 40.);
                if (std::abs(edge - right) < rate / 2. && std::abs(estimated - lines[i]) < 2 * rate) {
                    lines[i] = estimated;
                    previous = porch;
                    bad[i] = 0;
                }
            }
            if (bad[i]) lines[i] = original;
        }
    }
};
} // namespace vhs
