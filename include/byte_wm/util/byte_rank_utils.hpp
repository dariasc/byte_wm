/*
 * byte_rank_utils.hpp
 *
 * Shared inline helpers for PlainByteRank and CompressedByteRank.
 */

#ifndef BYTE_WM_UTIL_BYTE_RANK_UTILS_HPP
#define BYTE_WM_UTIL_BYTE_RANK_UTILS_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <byte_wm/simd/target_push.hpp>

#if defined(__GNUC__) || defined(__clang__)
#define BYTE_WM_UTIL_INLINE __attribute__((always_inline)) inline
#else
#define BYTE_WM_UTIL_INLINE inline
#endif

namespace byte_wm::detail {

// Find the largest index i in [lo, hi] (inclusive) such that count_at(i) <= target.
// Assumes count_at(lo) <= target or returns lo.
template <class CountFn>
BYTE_WM_UTIL_INLINE size_t search_prefix_exp_bin(size_t lo, size_t hi, uint64_t target, CountFn&& count_at) {
    if (lo >= hi) return lo;
    size_t low = lo;
    size_t step = 1;
    size_t high = std::min(lo + step, hi);
    while (high < hi && count_at(high) <= target) {
        low = high;
        step <<= 1;
        high = std::min(lo + step, hi);
    }
    size_t ans = low;
    while (low <= high) {
        const size_t mid = low + (high - low) / 2;
        if (count_at(mid) <= target) {
            ans = mid;
            low = mid + 1;
        } else {
            if (mid == lo) break;
            high = mid - 1;
        }
    }
    return ans;
}

// Interpolation-seeded bidirectional exponential bracket + binary search.
// Finds the largest index i in [lo, hi] (inclusive) such that count_at(i) <= target.
template <class CountT, class CountFn>
BYTE_WM_UTIL_INLINE size_t search_prefix_interp(size_t lo, size_t hi, CountT target,
                                                CountT c_low, CountT c_high, CountFn&& count_at) {
    if (lo >= hi) return lo;
    size_t est = lo;
    if (c_high > c_low && target > c_low) {
        if constexpr (sizeof(CountT) <= 4) {
            const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
            est = lo + static_cast<size_t>((static_cast<uint64_t>(target - c_low) * span) / (c_high - c_low));
        } else {
            const uint64_t span = static_cast<uint64_t>(hi - lo + 1);
            est = lo + static_cast<size_t>(((target - c_low) * span) / (c_high - c_low));
        }
        if (est > hi) est = hi;
    }

    size_t low = lo;
    size_t high = hi;
    if (count_at(est) <= target) {
        low = est;
        size_t step = 1;
        while (low + step <= hi && count_at(low + step) <= target) {
            low += step;
            step <<= 1;
        }
        high = std::min(hi, low + step - 1);
    } else {
        high = est;
        size_t step = 1;
        while (high > lo + step && count_at(high - step) > target) {
            high -= step;
            step <<= 1;
        }
        low = (high > lo + step) ? (high - step) : lo;
        if (high > lo) --high;
    }

    size_t ans = low;
    while (low <= high) {
        const size_t mid = low + (high - low) / 2;
        if (count_at(mid) <= target) {
            ans = mid;
            low = mid + 1;
        } else {
            if (mid == lo) break;
            high = mid - 1;
        }
    }
    return ans;
}

// Insertion-sort and group a tiny single-block slice for range_ranks.
template <size_t MaxLen, class GetByteFn, class RankFn>
BYTE_WM_UTIL_INLINE int range_ranks_small(size_t len, GetByteFn&& get_byte, RankFn&& rank_at,
                                          uint8_t syms[256], uint32_t out_rl[256], uint32_t out_rr[256]) {
    uint8_t tmp[MaxLen];
    for (size_t i = 0; i < len; ++i) {
        const uint8_t v = get_byte(i);
        size_t p = i;
        while (p > 0 && tmp[p - 1] > v) {
            tmp[p] = tmp[p - 1];
            --p;
        }
        tmp[p] = v;
    }
    int k = 0;
    for (size_t i = 0; i < len; ) {
        const uint8_t b = tmp[i];
        size_t j = i + 1;
        while (j < len && tmp[j] == b) ++j;
        const uint32_t rl = static_cast<uint32_t>(rank_at(b));
        syms[k] = b;
        out_rl[k] = rl;
        out_rr[k] = rl + static_cast<uint32_t>(j - i);
        ++k;
        i = j;
    }
    return k;
}

} // namespace byte_wm::detail

#undef BYTE_WM_UTIL_INLINE

#include <byte_wm/simd/target_pop.hpp>

#endif // BYTE_WM_UTIL_BYTE_RANK_UTILS_HPP
