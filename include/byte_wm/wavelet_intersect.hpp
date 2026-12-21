/*
 * wavelet_intersect.hpp
 *
 * SIMD-accelerated parallel multi-interval wavelet intersection for byte_wm
 * (supports both PlainByteRank / b-ring and CompressedByteRank / cb-ring,
 *  as well as heterogeneous WMs sharing the same k_byte in b-uring / cb-uring).
 */

#ifndef BYTE_WM_WAVELET_INTERSECT_HPP
#define BYTE_WM_WAVELET_INTERSECT_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(BYTE_WM_USE_SSE4)
#if defined(__clang__)
#pragma clang attribute push (__attribute__((target("sse4.1,popcnt"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("sse4.1,popcnt")
#endif
#elif defined(BYTE_WM_USE_AVX512)
#if defined(__clang__)
#pragma clang attribute push (__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,bmi2,popcnt"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,bmi2,popcnt")
#endif
#else
#if defined(__clang__)
#pragma clang attribute push (__attribute__((target("avx2,bmi2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,bmi2")
#endif
#endif

namespace byte_wm {

struct wavelet_intersect_workspace {
    std::vector<uint64_t> child_l[8];
    std::vector<uint64_t> child_r[8];
    std::vector<uint64_t> leaf_start;
    int multi_threshold = 0; // 0 = use rank index's default_multi_threshold (12 for raw, 6 for compressed)

    void ensure(size_t k) {
        const size_t needed = 256 * k;
        for (int d = 0; d < 8; ++d) {
            if (child_l[d].size() < needed) {
                child_l[d].resize(needed);
                child_r[d].resize(needed);
            }
        }
        if (leaf_start.size() < needed) {
            leaf_start.resize(needed);
        }
    }
};

namespace detail {

template <class Callback>
inline bool invoke_intersect_cb(Callback& cb, uint64_t val) {
    if constexpr (std::is_void_v<decltype(cb(val))>) {
        cb(val);
        return true;
    } else {
        return static_cast<bool>(cb(val));
    }
}

template <bool WithRanks, class WM, class Callback>
bool intersect_byte_wms_rec(const WM* const* wms, const WM* const* unique_wms,
                            const uint8_t* wm_group, size_t num_unique,
                            int k_byte, int d, size_t k,
                            const uint64_t* L, const uint64_t* R,
                            uint64_t prefix, wavelet_intersect_workspace& ws, Callback& cb) {
    // 1. Order active intervals by current length (insertion sort; k is small)
    size_t order[64] = {};
    for (size_t i = 0; i < k; ++i) order[i] = i;
    for (size_t i = 1; i < k; ++i) {
        const size_t key = order[i];
        const uint64_t key_len = R[key] - L[key];
        size_t j = i;
        while (j > 0 && (R[order[j - 1]] - L[order[j - 1]]) > key_len) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = key;
    }

    const size_t min_idx = order[0];

    // Fast Path: Singleton interval -> interleaved level-by-level verification.
    // Verifies byte `b` exists in all other intervals BEFORE doing any rank().
    if (L[min_idx] == R[min_idx]) {
        uint64_t val = prefix;
        size_t pos = L[min_idx];
        size_t cl[64], cr[64];
        for (size_t oi = 1; oi < k; ++oi) {
            cl[oi] = L[order[oi]];
            cr[oi] = R[order[oi]];
        }
        for (int ld = d; ld < k_byte; ++ld) {
            const auto& min_lvl = wms[min_idx]->byte_levels[ld];
            const uint8_t b = min_lvl.index.access(pos);
            val = (val << 8) | b;

            for (size_t oi = 1; oi < k; ++oi) {
                const auto& other_lvl = wms[order[oi]]->byte_levels[ld];
                if (!other_lvl.index.exists_in_range(cl[oi], cr[oi], b)) return true;
            }

            if (ld + 1 == k_byte) {
                if constexpr (!WithRanks) {
                    return invoke_intersect_cb(cb, val);
                } else {
                    uint64_t start_u[64];
                    for (size_t g = 0; g < num_unique; ++g) {
                        start_u[g] = unique_wms[g]->start_pos(val);
                    }
                    uint64_t out_rl[64], out_rr[64];
                    {
                        const uint64_t st = start_u[wm_group[min_idx]];
                        const uint64_t cur_l = min_lvl.C[b] + min_lvl.index.rank(b, pos);
                        out_rl[min_idx] = (cur_l >= st) ? (cur_l - st) : 0;
                        out_rr[min_idx] = out_rl[min_idx];
                    }
                    for (size_t oi = 1; oi < k; ++oi) {
                        const size_t idx_i = order[oi];
                        const auto& other_lvl = wms[idx_i]->byte_levels[ld];
                        auto [rl, rr] = other_lvl.index.rank_pair(b, cl[oi], cr[oi] + 1);
                        const uint64_t st = start_u[wm_group[idx_i]];
                        const uint64_t cur_l = other_lvl.C[b] + rl;
                        const uint64_t cur_r = other_lvl.C[b] + rr;
                        out_rl[idx_i] = (cur_l >= st) ? (cur_l - st) : 0;
                        out_rr[idx_i] = (cur_r >= st) ? (cur_r - st - 1) : 0;
                    }
                    return static_cast<bool>(cb(val, out_rl, out_rr));
                }
            }

            for (size_t oi = 1; oi < k; ++oi) {
                const auto& other_lvl = wms[order[oi]]->byte_levels[ld];
                auto [rl, rr] = other_lvl.index.rank_pair(b, cl[oi], cr[oi] + 1);
                cl[oi] = other_lvl.C[b] + rl;
                cr[oi] = other_lvl.C[b] + rr - 1;
            }
            pos = min_lvl.C[b] + min_lvl.index.rank(b, pos);
        }
        return true;
    }

    // Prefetch first two intervals' data
    wms[order[0]]->byte_levels[d].index.prefetch_data_at(L[order[0]]);
    if (k > 1) wms[order[1]]->byte_levels[d].index.prefetch_data_at(L[order[1]]);

    // Phase A: Compute 256-bit intersection bitmask across all k intervals (shortest first)
    alignas(32) uint64_t common[4];
    wms[order[0]]->byte_levels[d].index.collect_present_first(L[order[0]], R[order[0]], common);
    if ((common[0] | common[1] | common[2] | common[3]) == 0) return true;

    for (size_t oi = 1; oi < k; ++oi) {
        if (oi + 1 < k) {
            wms[order[oi + 1]]->byte_levels[d].index.prefetch_data_at(L[order[oi + 1]]);
        }
        if (!wms[order[oi]]->byte_levels[d].index.intersect_present_bytes(L[order[oi]], R[order[oi]], common)) {
            return true; // Pruned!
        }
    }

    const bool is_leaf = (d + 1 == k_byte);

    // Leaf level without ranks: emit all surviving bytes in ascending order, zero rank calls
    if constexpr (!WithRanks) {
        if (is_leaf) {
            for (int w = 0; w < 4; ++w) {
                uint64_t mask = common[w];
                while (mask) {
                    const int bit = __builtin_ctzll(mask);
                    const uint8_t b = static_cast<uint8_t>(w * 64 + bit);
                    if (!invoke_intersect_cb(cb, (prefix << 8) | b)) return false;
                    mask &= mask - 1;
                }
            }
            return true;
        }
    }

    // Extract surviving bytes in ascending order
    uint8_t syms[256];
    int m = 0;
    for (int w = 0; w < 4; ++w) {
        uint64_t mask = common[w];
        while (mask) {
            const int bit = __builtin_ctzll(mask);
            syms[m++] = static_cast<uint8_t>(w * 64 + bit);
            mask &= mask - 1;
        }
    }

    // Phase B: Descend all k intervals in parallel for all m surviving bytes
    uint64_t* cl = ws.child_l[d].data();
    uint64_t* cr = ws.child_r[d].data();

    for (size_t i = 0; i < k; ++i) {
        wms[i]->byte_levels[d].index.prefetch_rank_endpoints(L[i], R[i] + 1);
    }

    using rank_index_t = decltype(wms[0]->byte_levels[d].index);
    const int eff_threshold =
        std::min(16, (ws.multi_threshold > 0) ? ws.multi_threshold : rank_index_t::default_multi_threshold);

    if (m == 1) {
        const uint8_t b = syms[0];
        for (size_t i = 0; i < k; ++i) {
            const auto& lvl = wms[i]->byte_levels[d];
            const uint64_t base_c = lvl.C[b];
            auto [rl, rr] = is_leaf
                                ? lvl.index.rank_pair(b, L[i], R[i] + 1)
                                : lvl.index.rank_pair_prefetch_data(b, L[i], R[i] + 1,
                                                                    &wms[i]->byte_levels[d + 1].index, base_c);
            cl[i] = base_c + rl;
            cr[i] = base_c + rr - 1;
        }
    } else if (m <= eff_threshold) {
        uint32_t rl[16], rr[16];
        for (size_t i = 0; i < k; ++i) {
            const auto& lvl = wms[i]->byte_levels[d];
            lvl.index.rank_pair_multi(L[i], R[i] + 1, syms, m, rl, rr);
            for (int t = 0; t < m; ++t) {
                const uint64_t base_c = lvl.C[syms[t]];
                cl[t * k + i] = base_c + rl[t];
                cr[t * k + i] = base_c + rr[t] - 1;
            }
        }
    } else {
        alignas(32) uint32_t rl[256], rr[256];
        for (size_t i = 0; i < k; ++i) {
            const auto& lvl = wms[i]->byte_levels[d];
            lvl.index.rank_pair_all(L[i], R[i] + 1, rl, rr);
            for (int t = 0; t < m; ++t) {
                const uint8_t b = syms[t];
                const uint64_t base_c = lvl.C[b];
                cl[t * k + i] = base_c + rl[b];
                cr[t * k + i] = base_c + rr[b] - 1;
            }
        }
    }

    if constexpr (WithRanks) {
        if (is_leaf) {
            uint64_t out_rl[64], out_rr[64];
            if (m == 1) {
                const uint64_t val = (prefix << 8) | syms[0];
                uint64_t start_u[64];
                for (size_t g = 0; g < num_unique; ++g) {
                    start_u[g] = unique_wms[g]->start_pos(val);
                }
                for (size_t i = 0; i < k; ++i) {
                    const uint64_t st = start_u[wm_group[i]];
                    const uint64_t cur_l = cl[i];
                    const uint64_t cur_r_incl = cr[i];
                    out_rl[i] = (cur_l >= st) ? (cur_l - st) : 0;
                    out_rr[i] = (cur_r_incl >= st) ? (cur_r_incl - st) : 0;
                }
                return static_cast<bool>(cb(val, out_rl, out_rr));
            }

            // Share (k_byte - 1)-level prefix start across all m surviving leaf symbols
            uint64_t* start_leaf = ws.leaf_start.data();
            for (size_t g = 0; g < num_unique; ++g) {
                uint64_t* dst = start_leaf + g * 256;
                const uint64_t p_st = unique_wms[g]->start_pos_prefix(prefix);
                const auto& ulvl = unique_wms[g]->byte_levels[d];
                if (p_st == 0) {
                    for (int t = 0; t < m; ++t) dst[t] = ulvl.C[syms[t]];
                } else if (m <= eff_threshold) {
                    uint32_t rs[16];
                    ulvl.index.rank_multi_at(p_st, syms, m, rs);
                    for (int t = 0; t < m; ++t) dst[t] = ulvl.C[syms[t]] + rs[t];
                } else {
                    alignas(32) uint32_t rs_all[256];
                    ulvl.index.rank_all_at(p_st, rs_all);
                    for (int t = 0; t < m; ++t) {
                        const uint8_t b = syms[t];
                        dst[t] = ulvl.C[b] + rs_all[b];
                    }
                }
            }
            for (int t = 0; t < m; ++t) {
                const uint64_t val = (prefix << 8) | syms[t];
                for (size_t i = 0; i < k; ++i) {
                    const uint64_t st = start_leaf[static_cast<size_t>(wm_group[i]) * 256 + static_cast<size_t>(t)];
                    const uint64_t cur_l = cl[t * k + i];
                    const uint64_t cur_r_incl = cr[t * k + i];
                    out_rl[i] = (cur_l >= st) ? (cur_l - st) : 0;
                    out_rr[i] = (cur_r_incl >= st) ? (cur_r_incl - st) : 0;
                }
                if (!static_cast<bool>(cb(val, out_rl, out_rr))) return false;
            }
            return true;
        }
    }

    // 2-stage next-child prefetch: meta at t+2, payload at t+1
    if (m > 1) wms[0]->byte_levels[d + 1].index.prefetch_data_at(cl[k]);
    for (int t = 0; t < m; ++t) {
        if (t + 2 < m) {
            wms[0]->byte_levels[d + 1].index.prefetch_data_at(cl[(t + 2) * k]);
        }
        if (t + 1 < m) {
            const size_t base = static_cast<size_t>(t + 1) * k;
            wms[0]->byte_levels[d + 1].index.prefetch_payload_at(cl[base], cl[base] != cr[base]);
        }
        if (!intersect_byte_wms_rec<WithRanks>(wms, unique_wms, wm_group, num_unique,
                                               k_byte, d + 1, k, cl + t * k, cr + t * k,
                                               (prefix << 8) | syms[t], ws, cb)) {
            return false;
        }
    }
    return true;
}

} // namespace detail

// Stream all distinct values present in ALL k intervals [L[i], R[i]] on wms[i]
// in strict ascending order. All wms[i] must share the same k_byte.
// Returns false if callback requested early stop, true otherwise.
template <class WM, class Callback>
bool for_each_wavelet_intersect(const WM* const* wms, const uint64_t* L, const uint64_t* R,
                                size_t k, wavelet_intersect_workspace& ws, Callback&& cb) {
    if (k == 0 || k > 64) return true;
    if (k == 1) {
        if (L[0] > R[0] || wms[0]->empty()) return true;
        return wms[0]->for_each_value_in_range(L[0], R[0], [&](uint64_t v) {
            return detail::invoke_intersect_cb(cb, v);
        });
    }
    const int k_byte = wms[0]->k_byte;
    if (k_byte <= 0 || k_byte > 8) return true;
    for (size_t i = 0; i < k; ++i) {
        if (L[i] > R[i] || wms[i]->empty() || wms[i]->k_byte != k_byte) return true;
    }
    ws.ensure(k);
    return detail::intersect_byte_wms_rec<false>(wms, static_cast<const WM* const*>(nullptr), nullptr, 0,
                                                 k_byte, 0, k, L, R, 0, ws, cb);
}

// Convenience overload when all k intervals belong to the same WM.
template <class WM, class Callback,
          std::enable_if_t<!std::is_pointer_v<std::decay_t<WM>>, int> = 0>
bool for_each_wavelet_intersect(const WM& wm, const uint64_t* L, const uint64_t* R,
                                size_t k, wavelet_intersect_workspace& ws, Callback&& cb) {
    if (k == 0 || k > 64) return true;
    const WM* wms[64];
    for (size_t i = 0; i < k; ++i) wms[i] = &wm;
    return for_each_wavelet_intersect(static_cast<const WM* const*>(wms), L, R, k, ws, std::forward<Callback>(cb));
}

// Stream all distinct values in ALL k intervals along with each interval's exact
// backward_step rank pair [out_rl[i], out_rr[i]] (sharing start_pos per unique WM).
template <class WM, class Callback>
bool for_each_wavelet_intersect_with_ranks(const WM* const* wms, const uint64_t* L, const uint64_t* R,
                                           size_t k, wavelet_intersect_workspace& ws, Callback&& cb) {
    if (k == 0 || k > 64) return true;
    if (k == 1) {
        if (L[0] > R[0] || wms[0]->empty()) return true;
        return wms[0]->for_each_value_in_range_with_ranks(L[0], R[0], [&](uint64_t v, uint64_t rl, uint64_t rr) {
            return static_cast<bool>(cb(v, &rl, &rr));
        });
    }
    const int k_byte = wms[0]->k_byte;
    if (k_byte <= 0 || k_byte > 8) return true;

    const WM* unique_wms[64];
    uint8_t wm_group[64];
    size_t num_unique = 0;

    for (size_t i = 0; i < k; ++i) {
        if (L[i] > R[i] || wms[i]->empty() || wms[i]->k_byte != k_byte) return true;
        size_t g = 0;
        for (; g < num_unique; ++g) {
            if (unique_wms[g] == wms[i]) break;
        }
        if (g == num_unique) {
            unique_wms[num_unique++] = wms[i];
        }
        wm_group[i] = static_cast<uint8_t>(g);
    }

    ws.ensure(k);
    return detail::intersect_byte_wms_rec<true>(wms, unique_wms, wm_group, num_unique,
                                                k_byte, 0, k, L, R, 0, ws, cb);
}

} // namespace byte_wm

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif // BYTE_WM_WAVELET_INTERSECT_HPP
