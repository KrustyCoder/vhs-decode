#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace vhs {
inline double median(std::vector<double>& values) {
    auto mid = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), mid, values.end());
    if (values.size() % 2) return *mid;
    return (*mid + *std::max_element(values.begin(), mid)) / 2;
}

// Time-base correction with the decoder's 16-tap, 65536-phase sinc table.
// Match the reference's float products and double reduction order.
inline void resample(const float* data, std::size_t n, float* out, std::size_t count,
                     const double* positions, const double* wow, std::size_t nwow,
                     const float* lut, std::size_t offset, double smoothing,
                     double threshold, double shift) {
    if (!count) return;
    std::vector<double> scratch(wow, wow + nwow);
    const double center = median(scratch);
    for (auto& v : scratch) v = std::abs(v - center);
    const double mad = median(scratch);
    const double limit = mad > 0 ? threshold * mad : 0.001;
    const double alpha = smoothing > 0 ? 1.0 / smoothing : 0;
    double gain = 0;
    for (std::size_t i = 0; i < offset + count; ++i) {
        const double current = std::abs(wow[i] - center) > limit ? center : wow[i];
        gain = (i && smoothing > 0) ? std::fma(alpha, current - gain, gain) : current;
        if (i < offset) continue;

        const float coord = static_cast<float>(positions[i] + shift);
        if (!(coord >= 0 && coord < n))
            throw std::out_of_range("sample position outside input");
        const auto whole = static_cast<std::size_t>(coord);
        if (whole + 8 >= n) throw std::out_of_range("sinc window exceeds input");
        const auto phase = static_cast<std::size_t>((double(coord) - whole) * 65536 + 0.5);
        const float* weights = lut + 16 * phase;
        double taps[16];
        for (std::size_t t = 0; t < 16; ++t) {
            // Negative array indices wrap around in the reference implementation.
            const auto idx = (whole + t < 7 ? n : 0) + whole + t - 7;
            taps[t] = data[idx] * weights[t];
        }
        double sum = (taps[0] + taps[1]) + (taps[2] + taps[3]);
        for (int j = 4; j < 16; j += 3)
            sum += (taps[j] + taps[j + 1]) + taps[j + 2];
        out[i - offset] = gain * sum;
    }
}
} // namespace vhs
