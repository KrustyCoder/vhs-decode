#pragma once

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace vhs {
// Transposed direct form II. Keep both passes and their initial states
// in the sample type, matching sci-rs 0.4.1 (including float32 rounding).
template<class T>
struct Section {
    T b0, b1, b2, a1, a2, z0, z1;

    T step(T x) {
        const T y = b0 * x + z0;
        z0 = b1 * x - a1 * y + z1;
        z1 = b2 * x - a2 * y;
        return y;
    }
};

template<class T>
void filter(const double* coefficients, std::size_t count, const T* input,
            std::size_t n, T* output) {
    std::vector<Section<T>> cascade;
    T gain = 1;
    std::size_t zeros = 0, poles = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto* c = coefficients + 6 * i;
        if (c[3] != 1) throw std::invalid_argument("SOS requires normalized a0");
        const T b0 = c[0], b1 = c[1], b2 = c[2], a1 = c[4], a2 = c[5];
        zeros += b2 == 0;
        poles += a2 == 0;
        const T denominator = (1 + a1) + a2;
        const T first = b1 - a1 * b0;
        const T z = (first + (b2 - a2 * b0)) / denominator;
        cascade.push_back({b0, b1, b2, a1, a2, gain * z, gain * ((1 + a1) * z - first)});
        gain *= ((b0 + b1) + b2) / denominator;
    }

    // Odd reflection at each endpoint, with a shorter pad for odd orders.
    const std::size_t edge = 3 * (2 * count + 1 - std::min(zeros, poles));
    if (n <= edge) throw std::invalid_argument("input shorter than SOS padding");
    std::vector<T> work(n + 2 * edge);
    std::copy_n(input, n, work.begin() + edge);
    for (std::size_t i = 1; i <= edge; ++i) {
        work[edge - i] = 2 * input[0] - input[i];
        work[edge + n - 1 + i] = 2 * input[n - 1] - input[n - 1 - i];
    }
    auto pass = [&](auto begin, auto end) {
        const T initial = *begin;
        for (auto section : cascade) {
            // Each section's state already includes preceding sections' DC gain.
            section.z0 *= initial;
            section.z1 *= initial;
            for (auto it = begin; it != end; ++it) *it = section.step(*it);
        }
    };
    pass(work.begin(), work.end());
    pass(work.rbegin(), work.rend());
    std::copy_n(work.begin() + edge, n, output);
}
} // namespace vhs
