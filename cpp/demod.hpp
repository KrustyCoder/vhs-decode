#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace vhs {
// Preserve the single-precision approximation and evaluation order of the
// reference demodulator, including how it treats signed zero on the axes.
inline float phase(std::complex<double> z) {
    constexpr float pi = 3.14159265358979323846f;
    float x = static_cast<float>(z.real());
    const float y = static_cast<float>(z.imag());
    x += std::copysign(std::numeric_limits<float>::min(), x);
    const bool swap = std::abs(x) < std::abs(y);
    const float t = swap ? x / y : y / x;
    const float s = t * t;
    // https://mazzo.li/posts/vectorized-atan2.html
    float a = t * (0.99997726f + s * (-0.33262347f + s * (0.19354346f +
              s * (-0.11643287f + s * (0.05265332f - s * 0.01172120f)))));
    if (swap) a = (t >= 0 ? pi / 2 : -pi / 2) - a;
    if (x < 0) a += y >= 0 ? pi : -pi;
    return a;
}

inline void demodulate(const std::complex<double>* input, double* output,
                       std::size_t n, float frequency) {
    constexpr float tau = 6.28318530717958647692f;
    if (!n) return;
    output[0] = 0;
    float previous = phase(input[0]);
    for (std::size_t i = 1; i < n; ++i) {
        const float current = phase(input[i]);
        const float diff = current - previous;
        output[i] = (diff - std::floor(diff / tau) * tau) * frequency / tau;
        previous = current;
    }
}

inline void replace_spikes(double* signal, const double* alternative,
                           std::size_t n, double limit, std::size_t before,
                           std::size_t after) {
    // All candidates come from the original signal, even for overlapping windows.
    std::vector<std::size_t> spikes;
    for (std::size_t i = 0; i < n; ++i)
        if (signal[i] > limit) spikes.push_back(i);
    for (auto i : spikes) {
        const auto first = i - std::min(before, i);
        // The reference excludes the final sample.
        const auto last = i + std::min(after, n - 1 - i);
        if (last > first &&
            *std::max_element(alternative + first, alternative + last) <
            *std::max_element(signal + first, signal + last))
            std::copy(alternative + first, alternative + last, signal + first);
    }
}
} // namespace vhs
