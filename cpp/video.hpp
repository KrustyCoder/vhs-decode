#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace vhs {
using Index = std::ptrdiff_t;

// The order of addition matters when removing the DC level. Accumulate the
// non-wrapping part backwards, then the saved tail forwards.
template<class T>
void shift_dc(T& x, Index n, Index move) {
    if (!n) return;
    move = (move % n + n) % n;
    double sum = 0;
    for (Index i = n - move; i > 0; --i) sum += x(i - 1);
    for (Index i = n - move; i < n; ++i) sum += x(i);
    const double mean = sum / n;
    std::vector<double> tail(move);
    for (Index i = 0; i < move; ++i) tail[i] = x(n - move + i);
    for (Index i = n - move; i > 0; --i) x(i - 1 + move) = x(i - 1) - mean;
    for (Index i = 0; i < move; ++i) x(i) = tail[i] - mean;
}

enum class Comb { Luma, Pal, Ntsc };

template<class T, class View>
void comb(View& x, Index n, Index width, Comb mode, T limit) {
    if (width <= 0) throw std::invalid_argument("line length must be positive");
    if (!n) return;
    std::vector<T> original(n);
    for (Index i = 0; i < n; ++i) original[i] = x(i);
    if (mode == Comb::Luma) {
        width %= n;
        for (Index i = 0; i < n; ++i) {
            const T ahead = original[i] - original[(i + width) % n];
            const T behind = original[i] - original[(i + n - width) % n];
            x(i) -= std::min(limit, std::max(-limit, ahead + behind)) / 2;
        }
    } else {
        const Index lines = n / width;
        if (lines <= 18) return;
        // PAL subtracts the delayed line first, NTSC the advanced one.
        const Index delta = mode == Comb::Pal ? -2 * width : width;
        for (Index i = 16 * width; i < (lines - 2) * width; ++i)
            x(i) = (2.0 * original[i] - original[i + delta] - original[i - delta]) / 4;
    }
}

template<class View>
std::vector<std::pair<Index, Index>> dropouts(const View& env, Index start, Index end,
                                             double low, double high, Index merge) {
    std::vector<std::pair<Index, Index>> result;
    for (Index i = start; i < end; ++i) {
        if (env(i) <= low) {
            // The original detector ignores a new crossing within the gap
            // threshold. It does not reopen the preceding closed interval.
            if (result.empty() || (result.back().second >= 0 && i - result.back().second > merge))
                result.emplace_back(i, -1);
        } else if (env(i) >= high && !result.empty() && result.back().second < 0) {
            result.back().second = i;
        }
    }
    if (!result.empty() && result.back().second < 0) result.back().second = end;
    return result;
}
} // namespace vhs
