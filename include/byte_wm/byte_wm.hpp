/*
 * byte_wm.hpp
 *
 * Pure Byte-at-a-Time (Radix-256) Wavelet Matrix.
 * All levels are 256-ary byte arrays scanned via AVX2 vectorization.
 * The bitwidth is always rounded up to the nearest multiple of 8 (zero binary levels).
 */

#ifndef BYTE_WM_BYTE_WM_HPP
#define BYTE_WM_BYTE_WM_HPP

#include <byte_wm/byte_level.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <numeric>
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

struct leap_cache {
    uint64_t cached_ans = 0;
    uint8_t seen_mask = 0;
    uint8_t present_valid = 0;
    uint8_t ranks_valid = 0;
    uint8_t start_all_valid = 0;
    uint8_t start_visit_cnt[8]{};
    const void* start_wm = nullptr;
    uint64_t start_cached_val = 0;
    uint64_t l_stack[12]{};
    uint64_t r_stack[12]{};
    uint64_t start_stack[8]{};
    uint64_t present_stack[8][4]{};
    alignas(64) uint32_t rl_stack[7][256]{};
    alignas(64) uint32_t rr_stack[7][256]{};
    alignas(64) uint32_t start_all[7][256]{};

    leap_cache() noexcept = default;
    leap_cache(const leap_cache& o) noexcept
        : cached_ans(o.cached_ans),
          seen_mask(o.seen_mask),
          present_valid(o.present_valid),
          ranks_valid(o.ranks_valid),
          start_all_valid(o.start_all_valid),
          start_wm(o.start_wm),
          start_cached_val(o.start_cached_val) {
        if (cached_ans != 0) {
            for (int i = 0; i < 12; ++i) {
                l_stack[i] = o.l_stack[i];
                r_stack[i] = o.r_stack[i];
            }
            for (int i = 0; i < 8; ++i) {
                if ((present_valid >> i) & 1U) {
                    for (int w = 0; w < 4; ++w) present_stack[i][w] = o.present_stack[i][w];
                }
            }
            for (int i = 0; i < 7; ++i) {
                if ((ranks_valid >> i) & 1U) {
                    std::memcpy(rl_stack[i], o.rl_stack[i], sizeof(rl_stack[i]));
                    std::memcpy(rr_stack[i], o.rr_stack[i], sizeof(rr_stack[i]));
                }
            }
        }
        if (start_cached_val != 0) {
            for (int i = 0; i < 8; ++i) {
                start_stack[i] = o.start_stack[i];
                start_visit_cnt[i] = o.start_visit_cnt[i];
            }
            for (int i = 0; i < 7; ++i) {
                if ((start_all_valid >> i) & 1U) {
                    std::memcpy(start_all[i], o.start_all[i], sizeof(start_all[i]));
                }
            }
        }
    }
    leap_cache& operator=(const leap_cache& o) noexcept {
        cached_ans = o.cached_ans;
        seen_mask = o.seen_mask;
        present_valid = o.present_valid;
        ranks_valid = o.ranks_valid;
        start_all_valid = o.start_all_valid;
        start_wm = o.start_wm;
        start_cached_val = o.start_cached_val;
        if (cached_ans != 0) {
            for (int i = 0; i < 12; ++i) {
                l_stack[i] = o.l_stack[i];
                r_stack[i] = o.r_stack[i];
            }
            for (int i = 0; i < 8; ++i) {
                if ((present_valid >> i) & 1U) {
                    for (int w = 0; w < 4; ++w) present_stack[i][w] = o.present_stack[i][w];
                }
            }
            for (int i = 0; i < 7; ++i) {
                if ((ranks_valid >> i) & 1U) {
                    std::memcpy(rl_stack[i], o.rl_stack[i], sizeof(rl_stack[i]));
                    std::memcpy(rr_stack[i], o.rr_stack[i], sizeof(rr_stack[i]));
                }
            }
        }
        if (start_cached_val != 0) {
            for (int i = 0; i < 8; ++i) {
                start_stack[i] = o.start_stack[i];
                start_visit_cnt[i] = o.start_visit_cnt[i];
            }
            for (int i = 0; i < 7; ++i) {
                if ((start_all_valid >> i) & 1U) {
                    std::memcpy(start_all[i], o.start_all[i], sizeof(start_all[i]));
                }
            }
        }
        return *this;
    }
    void reset() noexcept {
        cached_ans = 0;
        seen_mask = 0;
        present_valid = 0;
        ranks_valid = 0;
        start_all_valid = 0;
        for (int i = 0; i < 8; ++i) start_visit_cnt[i] = 0;
        start_wm = nullptr;
        start_cached_val = 0;
    }
};

template <size_t B_SIZE = 2048,
          template <size_t, size_t> class ByteRank = detail::PlainByteRank>
class byte_wm {
public:
    static constexpr bool is_multiary = true;
    typedef uint64_t value_type;
    typedef uint64_t size_type;

    struct node_type {
        size_type offset = 0;
        size_type size = 0;
        size_type level = 0;
        value_type prefix = 0;
    };

    struct ByteLevel {
        ByteRank<B_SIZE, 65536> index;
        std::vector<uint64_t> C; // Prefix counts (257 entries)
    };

    size_type n = 0;
    int w = 8;
    int k_byte = 1;
    size_type total_levels = 1;
    size_type max_level = 1;
    value_type max_val = 0;

    std::vector<ByteLevel> byte_levels;

    byte_wm() = default;

    template <class Container>
    explicit byte_wm(const Container& input) {
        build(input);
    }

    template <class Container>
    void build(const Container& input) {
        n = input.size();
        if (n == 0) {
            w = 8;
            k_byte = 1;
            total_levels = max_level = 1;
            max_val = 0;
            byte_levels.resize(1);
            byte_levels[0].C.assign(257, 0);
            return;
        }

        max_val = 0;
        for (size_t i = 0; i < n; ++i) {
            if (static_cast<uint64_t>(input[i]) > max_val) {
                max_val = input[i];
            }
        }

        uint8_t raw_w = (max_val == 0) ? 1 : (64 - __builtin_clzll(max_val));
        k_byte = (raw_w + 7) / 8;
        w = k_byte * 8;
        total_levels = max_level = k_byte;

        byte_levels.resize(k_byte);

        std::vector<uint64_t> arr(n);
        for (size_t i = 0; i < n; ++i) arr[i] = input[i];

        for (int l = 0; l < k_byte; ++l) {
            int shift = (k_byte - 1 - l) * 8;
            std::vector<uint8_t> lvl_data(n);
            byte_levels[l].C.assign(257, 0);

            for (size_t i = 0; i < n; ++i) {
                uint8_t byte = (arr[i] >> shift) & 0xFF;
                lvl_data[i] = byte;
                byte_levels[l].C[byte + 1]++;
            }
            for (int c = 1; c <= 256; ++c) byte_levels[l].C[c] += byte_levels[l].C[c - 1];

            byte_levels[l].index.build(lvl_data);

            std::vector<uint64_t> next_arr(n);
            std::vector<uint64_t> write_pos = byte_levels[l].C;
            for (size_t i = 0; i < n; ++i) {
                uint8_t byte = lvl_data[i];
                next_arr[write_pos[byte]++] = arr[i];
            }
            arr = std::move(next_arr);
        }
    }

    inline size_type size() const { return n; }
    inline bool empty() const { return n == 0; }

    inline size_type start_pos(value_type val) const {
        if (__builtin_expect(n == 0 || val > max_val, 0)) return n;
        size_type idx = 0;
        for (int l = 0; l < k_byte; ++l) {
            uint8_t byte = (val >> ((k_byte - 1 - l) * 8)) & 0xFF;
            uint64_t base_c = byte_levels[l].C[byte];
            const auto* next_idx = (l + 1 < k_byte) ? &byte_levels[l + 1].index : nullptr;
            uint8_t next_b = (l + 1 < k_byte) ? ((val >> ((k_byte - 2 - l) * 8)) & 0xFF) : 0;
            idx = base_c + (idx == 0 ? 0 : byte_levels[l].index.rank_prefetch_next(byte, idx, next_idx, next_b, base_c));
        }
        return idx;
    }

    // Bucket start entering the leaf level (k_byte - 1) for the top (k_byte - 1) bytes `prefix`
    inline size_type start_pos_prefix(value_type prefix) const {
        if (__builtin_expect(n == 0 || k_byte <= 1, 0)) return 0;
        const int last = k_byte - 1;
        size_type idx = byte_levels[0].C[(prefix >> ((last - 1) * 8)) & 0xFF];
        for (int l = 1; l < last; ++l) {
            const uint8_t byte = (prefix >> ((last - 1 - l) * 8)) & 0xFF;
            const uint64_t base_c = byte_levels[l].C[byte];
            const auto* next_idx = (l + 1 < last) ? &byte_levels[l + 1].index : nullptr;
            const uint8_t next_b = (l + 1 < last) ? ((prefix >> ((last - 2 - l) * 8)) & 0xFF) : 0;
            idx = base_c + (idx == 0 ? 0 : byte_levels[l].index.rank_prefetch_next(byte, idx, next_idx, next_b, base_c));
        }
        return idx;
    }

    // Access operator[]: symbol at 0-indexed position idx
    inline value_type operator[](size_type idx) const {
        assert(idx < n);
        value_type val = 0;
        for (int l = 0; l < k_byte; ++l) {
            uint8_t byte = byte_levels[l].index.access(idx);
            val = (val << 8) | byte;
            if (l + 1 < k_byte) {
                idx = byte_levels[l].C[byte] + byte_levels[l].index.rank(byte, idx);
            }
        }
        return val;
    }

    // Rank of symbol val in [0..pos-1]
    inline size_type rank(size_type pos, value_type val) const {
        if (__builtin_expect(pos == 0 || val > max_val || n == 0, 0)) return 0;
        if (__builtin_expect(pos > n, 0)) pos = n;

        const uint8_t b0 = (val >> ((k_byte - 1) * 8)) & 0xFF;
        if (k_byte == 1) {
            return byte_levels[0].index.rank(b0, pos);
        }

        const uint64_t base0 = byte_levels[0].C[b0];
        const uint8_t b1 = (val >> ((k_byte - 2) * 8)) & 0xFF;
        size_type start = base0;
        size_type idx = base0 + byte_levels[0].index.rank_prefetch_next(
            b0, pos, &byte_levels[1].index, b1, base0);
        if (idx == start) return 0;

        for (int l = 1; l < k_byte - 2; ++l) {
            const uint8_t byte = (val >> ((k_byte - 1 - l) * 8)) & 0xFF;
            const uint64_t base_c = byte_levels[l].C[byte];
            const auto* next_idx = &byte_levels[l + 1].index;
            const uint8_t next_b = (val >> ((k_byte - 2 - l) * 8)) & 0xFF;
            auto [rs, ri] = byte_levels[l].index.rank_pair_prefetch_next(byte, start, idx, next_idx, next_b, base_c);
            start = base_c + rs;
            idx = base_c + ri;
            if (idx == start) return 0;
        }
        if (k_byte >= 3) {
            const int l = k_byte - 2;
            const uint8_t byte = (val >> 8) & 0xFF;
            const uint64_t base_c = byte_levels[l].C[byte];
            const auto* next_idx = &byte_levels[l + 1].index;
            auto [rs, ri] = byte_levels[l].index.rank_pair_prefetch_data(byte, start, idx, next_idx, base_c);
            start = base_c + rs;
            idx = base_c + ri;
            if (idx == start) return 0;
        }

        const uint8_t b_last = val & 0xFF;
        return byte_levels[k_byte - 1].index.count_in_range(b_last, start, idx);
    }

    // Select: 1-indexed occurrence k of val
    inline size_type select(size_type k_1indexed, value_type val) const {
        if (__builtin_expect(k_1indexed == 0 || val > max_val || n == 0, 0)) return n;
        const size_type k_occ = k_1indexed - 1;

        const uint8_t b0 = (val >> ((k_byte - 1) * 8)) & 0xFF;
        size_type start = byte_levels[0].C[b0];
        size_type end = byte_levels[0].C[b0 + 1];
        if (__builtin_expect(k_occ >= end - start, 0)) return n;

        if (k_byte == 1) {
            return byte_levels[0].index.select(b0, k_occ);
        }

        for (int l = 1; l < k_byte - 2; ++l) {
            const uint8_t byte = (val >> ((k_byte - 1 - l) * 8)) & 0xFF;
            const uint64_t base_c = byte_levels[l].C[byte];
            const auto* next_idx = &byte_levels[l + 1].index;
            const uint8_t next_b = (val >> ((k_byte - 2 - l) * 8)) & 0xFF;
            auto [rs, re] = byte_levels[l].index.rank_pair_prefetch_next(byte, start, end, next_idx, next_b, base_c);
            start = base_c + rs;
            end = base_c + re;
            if (__builtin_expect(k_occ >= end - start, 0)) return n;
        }
        if (k_byte >= 3) {
            const int l = k_byte - 2;
            const uint8_t byte = (val >> 8) & 0xFF;
            const uint64_t base_c = byte_levels[l].C[byte];
            const auto* next_idx = &byte_levels[l + 1].index;
            auto [rs, re] = byte_levels[l].index.rank_pair_prefetch_data(byte, start, end, next_idx, base_c);
            start = base_c + rs;
            end = base_c + re;
            if (__builtin_expect(k_occ >= end - start, 0)) return n;
        }

        const uint8_t b_last = val & 0xFF;
        size_type idx = byte_levels[k_byte - 1].index.select_in_range(b_last, start, end, k_occ);
        if (__builtin_expect(idx >= end, 0)) return n;

        for (int l = k_byte - 2; l >= 0; --l) {
            const uint8_t byte = (val >> ((k_byte - 1 - l) * 8)) & 0xFF;
            idx = byte_levels[l].index.select(byte, idx - byte_levels[l].C[byte]);
        }
        return idx;
    }

    // Inverse select: returns {rank(pos, c), c} where c = (*this)[pos] in a single downward pass
    inline std::pair<size_type, value_type> inverse_select(size_type pos) const {
        assert(pos < n);
        const uint8_t b0 = byte_levels[0].index.access(pos);
        if (k_byte == 1) {
            return {byte_levels[0].index.rank(b0, pos), static_cast<value_type>(b0)};
        }

        value_type val = b0;
        const uint64_t base0 = byte_levels[0].C[b0];
        size_type start = base0;
        size_type cur_pos = base0 + byte_levels[0].index.rank_prefetch_data(
            b0, pos, &byte_levels[1].index, base0);

        for (int l = 1; l < k_byte - 1; ++l) {
            const uint8_t byte = byte_levels[l].index.access(cur_pos);
            val = (val << 8) | byte;
            const uint64_t base_c = byte_levels[l].C[byte];
            auto [rs, rp] = byte_levels[l].index.rank_pair(byte, start, cur_pos);
            start = base_c + rs;
            cur_pos = base_c + rp;
        }

        const uint8_t b_last = byte_levels[k_byte - 1].index.access(cur_pos);
        val = (val << 8) | b_last;
        const size_type rnk = byte_levels[k_byte - 1].index.count_in_range(b_last, start, cur_pos);
        return {rnk, val};
    }

    // select_next: finds occurrence r+1 of symbol c after position i
    inline std::pair<size_type, size_type> select_next(size_type i, value_type c, size_type n_elems) const {
        if (i > n || c > max_val) return {0, 0};
        size_type idx = i;
        size_type start = 0;
        size_type idx_stack[8]{};

        for (int l = 0; l < k_byte; ++l) {
            idx_stack[l] = idx;
            uint8_t byte = (c >> ((k_byte - 1 - l) * 8)) & 0xFF;
            uint64_t base_c = byte_levels[l].C[byte];
            auto [rs, ri] = byte_levels[l].index.rank_pair(byte, start, idx);
            start = base_c + rs;
            idx = base_c + ri;
        }

        size_type r = (idx >= start) ? (idx - start) : 0;
        size_type occ = r + 1;
        if (occ > n_elems) return {0, 0};

        size_type leaf_pos = start + r;
        for (int l = k_byte - 1; l >= 0; --l) {
            uint8_t byte = (c >> ((k_byte - 1 - l) * 8)) & 0xFF;
            if constexpr (std::is_same_v<ByteRank<B_SIZE, 65536>, detail::PlainByteRank<B_SIZE, 65536>>) {
                leaf_pos = byte_levels[l].index.select_from(byte, leaf_pos - byte_levels[l].C[byte], idx_stack[l]);
            } else {
                leaf_pos = byte_levels[l].index.select(byte, leaf_pos - byte_levels[l].C[byte]);
            }
        }
        if (leaf_pos >= n) return {0, 0};
        return {leaf_pos, r};
    }

    inline std::pair<size_type, size_type> select_next_interp(size_type i, value_type c, size_type n_elems) const {
        if (i > n || c > max_val) return {0, 0};
        size_type idx = i;
        size_type start = 0;
        size_type idx_stack[8]{};

        for (int l = 0; l < k_byte; ++l) {
            idx_stack[l] = idx;
            uint8_t byte = (c >> ((k_byte - 1 - l) * 8)) & 0xFF;
            uint64_t base_c = byte_levels[l].C[byte];
            auto [rs, ri] = byte_levels[l].index.rank_pair(byte, start, idx);
            start = base_c + rs;
            idx = base_c + ri;
        }

        size_type r = (idx >= start) ? (idx - start) : 0;
        size_type occ = r + 1;
        if (occ > n_elems) return {0, 0};

        size_type leaf_pos = start + r;
        for (int l = k_byte - 1; l >= 0; --l) {
            uint8_t byte = (c >> ((k_byte - 1 - l) * 8)) & 0xFF;
            if constexpr (std::is_same_v<ByteRank<B_SIZE, 65536>, detail::PlainByteRank<B_SIZE, 65536>>) {
                leaf_pos = byte_levels[l].index.select_interp(byte, leaf_pos - byte_levels[l].C[byte], idx_stack[l]);
            } else {
                leaf_pos = byte_levels[l].index.select(byte, leaf_pos - byte_levels[l].C[byte]);
            }
        }
        if (leaf_pos >= n) return {0, 0};
        return {leaf_pos, r};
    }

    // Count occurrences of val in [left..right] without computing global bucket start
    inline size_type range_count(size_type left, size_type right, value_type val) const {
        if (__builtin_expect(left >= n || left > right || val > max_val, 0)) return 0;
        if (__builtin_expect(right >= n, 0)) right = n - 1;
        if (left == right) {
            size_type idx = left;
            for (int l = 0; l < k_byte; ++l) {
                const uint8_t target_b = (val >> ((k_byte - 1 - l) * 8)) & 0xFF;
                const uint8_t b = byte_levels[l].index.access(idx);
                if (b != target_b) return 0;
                if (l + 1 < k_byte) {
                    idx = byte_levels[l].C[b] + byte_levels[l].index.rank(b, idx);
                }
            }
            return 1;
        }

        size_type cur_l = left;
        size_type cur_r = right + 1;
        for (int l = 0; l < k_byte - 1; ++l) {
            const uint8_t byte = (val >> ((k_byte - 1 - l) * 8)) & 0xFF;
            const uint64_t base_c = byte_levels[l].C[byte];
            const auto* next_idx = &byte_levels[l + 1].index;
            const uint8_t next_b = (val >> ((k_byte - 2 - l) * 8)) & 0xFF;
            if (cur_r - cur_l == 1) {
                if (byte_levels[l].index.access(cur_l) != byte) return 0;
                const size_type rl = byte_levels[l].index.rank_prefetch_next(byte, cur_l, next_idx, next_b, base_c);
                cur_l = base_c + rl;
                cur_r = cur_l + 1;
            } else {
                auto [rl, rr] = byte_levels[l].index.rank_pair_prefetch_next(byte, cur_l, cur_r, next_idx, next_b, base_c);
                if (rl >= rr) return 0;
                cur_l = base_c + rl;
                cur_r = base_c + rr;
            }
        }
        return byte_levels[k_byte - 1].index.count_in_range(val & 0xFF, cur_l, cur_r);
    }

    // Backward step: single-pass joint tracking of left, right, and bucket start
    inline std::pair<size_type, size_type> backward_step(size_type left, size_type right, value_type val) const {
        if (__builtin_expect(left > right || val > max_val || n == 0, 0)) return {1, 0};
        if (__builtin_expect(right >= n, 0)) right = n - 1;

        const uint8_t b0 = (val >> ((k_byte - 1) * 8)) & 0xFF;
        const uint64_t base0 = byte_levels[0].C[b0];
        if (k_byte == 1) {
            if (left == right) {
                if (byte_levels[0].index.access(left) != b0) return {1, 0};
                const size_type rl = byte_levels[0].index.rank(b0, left);
                return {rl, rl};
            }
            auto [rl, rr] = byte_levels[0].index.rank_pair(b0, left, right + 1);
            if (rl >= rr) return {1, 0};
            return {rl, rr - 1};
        }

        const uint8_t b1 = (val >> ((k_byte - 2) * 8)) & 0xFF;
        size_type cur_l, cur_r;
        if (left == right) {
            if (byte_levels[0].index.access(left) != b0) return {1, 0};
            const size_type rl = (k_byte == 2)
                ? byte_levels[0].index.rank_prefetch_data(b0, left, &byte_levels[1].index, base0)
                : byte_levels[0].index.rank_prefetch_next(b0, left, &byte_levels[1].index, b1, base0);
            cur_l = base0 + rl;
            cur_r = cur_l + 1;
        } else {
            auto [rl, rr] = (k_byte == 2)
                ? byte_levels[0].index.rank_pair_prefetch_data(b0, left, right + 1, &byte_levels[1].index, base0)
                : byte_levels[0].index.rank_pair_prefetch_next(b0, left, right + 1, &byte_levels[1].index, b1, base0);
            if (rl >= rr) return {1, 0};
            cur_l = base0 + rl;
            cur_r = base0 + rr;
        }

        size_type start = base0;
        const int last = k_byte - 1;
        for (int l = 1; l < last; ++l) {
            const uint8_t byte = (val >> ((k_byte - 1 - l) * 8)) & 0xFF;
            const uint64_t base_c = byte_levels[l].C[byte];
            const auto* next_idx = &byte_levels[l + 1].index;
            const uint8_t next_b = (val >> ((k_byte - 2 - l) * 8)) & 0xFF;
            const bool to_leaf = (l + 1 == last);
            const size_type prev_l = cur_l;

            if (cur_r - cur_l == 1) {
                if (byte_levels[l].index.access(cur_l) != byte) return {1, 0};
                if (start != prev_l) {
                    byte_levels[l].index.prefetch_rank_at(byte, start);
                }
                const size_type rl = to_leaf
                    ? byte_levels[l].index.rank_prefetch_data(byte, cur_l, next_idx, base_c)
                    : byte_levels[l].index.rank_prefetch_next(byte, cur_l, next_idx, next_b, base_c);
                cur_l = base_c + rl;
                cur_r = cur_l + 1;
            } else {
                if (start != prev_l) {
                    byte_levels[l].index.prefetch_rank_at(byte, start);
                }
                auto [rl, rr] = to_leaf
                    ? byte_levels[l].index.rank_pair_prefetch_data(byte, cur_l, cur_r, next_idx, base_c)
                    : byte_levels[l].index.rank_pair_prefetch_next(byte, cur_l, cur_r, next_idx, next_b, base_c);
                if (rl >= rr) return {1, 0};
                cur_l = base_c + rl;
                cur_r = base_c + rr;
            }

            if (start == prev_l) {
                start = cur_l;
            } else if (start == 0) {
                start = base_c;
            } else {
                start = base_c + (to_leaf
                    ? byte_levels[l].index.rank_prefetch_data(byte, start, next_idx, base_c)
                    : byte_levels[l].index.rank_prefetch_next(byte, start, next_idx, next_b, base_c));
            }
        }

        // Leaf level: use count_in_range shortcut on short buckets to avoid blocks/superblocks DRAM misses
        const uint8_t b_last = val & 0xFF;
        const auto& lidx = byte_levels[last].index;
        if (cur_r - cur_l == 1) {
            if (lidx.access(cur_l) != b_last) return {1, 0};
            const size_type r_l = (cur_l > start) ? lidx.count_in_range(b_last, start, cur_l) : 0;
            return {r_l, r_l};
        }
        if (cur_r - start <= B_SIZE) {
            const size_type cnt = lidx.count_in_range(b_last, cur_l, cur_r);
            if (cnt == 0) return {1, 0};
            const size_type r_l = (cur_l > start) ? lidx.count_in_range(b_last, start, cur_l) : 0;
            return {r_l, r_l + cnt - 1};
        }
        if (start != cur_l) {
            lidx.prefetch_rank_at(b_last, start);
        }
        auto [rl, rr] = lidx.rank_pair(b_last, cur_l, cur_r);
        if (rl >= rr) return {1, 0};
        const size_type rs = (start == cur_l) ? rl : (start == 0 ? 0 : lidx.rank(b_last, start));
        return {rl - rs, rr - rs - 1};
    }

    template <class Cache>
    inline std::pair<size_type, size_type> backward_step(size_type left, size_type right, value_type val, Cache& cache) const {
        if (__builtin_expect(left > right || val > max_val || n == 0, 0)) return {1, 0};
        if (__builtin_expect(right >= n, 0)) right = n - 1;

        if (cache.cached_ans != val || val == 0 || k_byte == 0) {
            return backward_step(left, right, val);
        }

        const int last = k_byte - 1;
        size_type cur_l = cache.l_stack[last];
        size_type cur_r = cache.r_stack[last] + 1;
        const uint8_t b_last = val & 0xFF;

        if (k_byte == 1) {
            if (cur_r - cur_l == 1) {
                if (byte_levels[0].index.access(cur_l) != b_last) return {1, 0};
                const size_type rl = byte_levels[0].index.rank(b_last, cur_l);
                return {rl, rl};
            }
            auto [rl, rr] = byte_levels[0].index.rank_pair(b_last, cur_l, cur_r);
            if (rl >= rr) return {1, 0};
            return {rl, rr - 1};
        }

        int matched = 0;
        if (cache.start_wm == this && cache.start_cached_val != 0) {
            while (matched < last) {
                const int shift = (k_byte - 1 - matched) * 8;
                if (((val >> shift) & 0xFF) != ((cache.start_cached_val >> shift) & 0xFF)) break;
                ++matched;
            }
        } else {
            cache.start_wm = this;
            cache.start_cached_val = 0;
            cache.start_all_valid = 0;
            for (int j = 0; j < last; ++j) cache.start_visit_cnt[j] = 0;
        }

        size_type start;
        if (matched == 0) {
            cache.start_all_valid = 0;
            for (int j = 0; j < last; ++j) cache.start_visit_cnt[j] = 0;
            start = byte_levels[0].C[(val >> ((k_byte - 1) * 8)) & 0xFF];
            cache.start_stack[1] = start;
            matched = 1;
        } else {
            const uint8_t keep = static_cast<uint8_t>((1U << (matched + 1)) - 1U);
            cache.start_all_valid &= keep;
            for (int j = matched + 1; j < last; ++j) cache.start_visit_cnt[j] = 0;
            start = cache.start_stack[matched];
        }

        for (int l = matched; l < last; ++l) {
            const uint8_t b = (val >> ((k_byte - 1 - l) * 8)) & 0xFF;
            const uint64_t bc = byte_levels[l].C[b];
            if (start == 0) {
                start = bc;
            } else if ((cache.start_all_valid >> l) & 1U) {
                start = bc + cache.start_all[l][b];
            } else if (++cache.start_visit_cnt[l] >= 4U) {
                byte_levels[l].index.rank_all_at(start, cache.start_all[l]);
                cache.start_all_valid |= static_cast<uint8_t>(1U << l);
                start = bc + cache.start_all[l][b];
            } else {
                const auto* next_idx = (l + 1 < last) ? &byte_levels[l + 1].index : nullptr;
                const uint8_t next_b = (l + 1 < last) ? ((val >> ((k_byte - 2 - l) * 8)) & 0xFF) : 0;
                start = bc + byte_levels[l].index.rank_prefetch_next(b, start, next_idx, next_b, bc);
            }
            cache.start_stack[l + 1] = start;
        }
        cache.start_cached_val = val;

        const auto& lidx = byte_levels[last].index;
        if (cur_r - cur_l == 1) {
            if (lidx.access(cur_l) != b_last) return {1, 0};
            const size_type r_l = (cur_l > start) ? lidx.count_in_range(b_last, start, cur_l) : 0;
            return {r_l, r_l};
        }
        if (cur_r - start <= B_SIZE) {
            const size_type cnt = lidx.count_in_range(b_last, cur_l, cur_r);
            if (cnt == 0) return {1, 0};
            const size_type r_l = (cur_l > start) ? lidx.count_in_range(b_last, start, cur_l) : 0;
            return {r_l, r_l + cnt - 1};
        }
        if (start != cur_l) {
            lidx.prefetch_rank_at(b_last, start);
        }
        auto [rl, rr] = lidx.rank_pair(b_last, cur_l, cur_r);
        if (rl >= rr) return {1, 0};
        const size_type rs = (start == cur_l) ? rl : (start == 0 ? 0 : lidx.rank(b_last, start));
        return {rl - rs, rr - rs - 1};
    }

    template <class Cache>
    inline std::pair<size_type, size_type> backward_step(size_type left, size_type right, value_type val, const Cache& cache) const {
        if (__builtin_expect(left > right || val > max_val || n == 0, 0)) return {1, 0};
        if (__builtin_expect(right >= n, 0)) right = n - 1;

        if (cache.cached_ans != val || val == 0 || k_byte == 0) {
            return backward_step(left, right, val);
        }

        const int last = k_byte - 1;
        size_type cur_l = cache.l_stack[last];
        size_type cur_r = cache.r_stack[last] + 1;
        const uint8_t b_last = val & 0xFF;

        if (k_byte == 1) {
            if (cur_r - cur_l == 1) {
                if (byte_levels[0].index.access(cur_l) != b_last) return {1, 0};
                const size_type rl = byte_levels[0].index.rank(b_last, cur_l);
                return {rl, rl};
            }
            auto [rl, rr] = byte_levels[0].index.rank_pair(b_last, cur_l, cur_r);
            if (rl >= rr) return {1, 0};
            return {rl, rr - 1};
        }

        size_type start = byte_levels[0].C[(val >> ((k_byte - 1) * 8)) & 0xFF];
        for (int l = 1; l < last; ++l) {
            const uint8_t b = (val >> ((k_byte - 1 - l) * 8)) & 0xFF;
            const uint64_t bc = byte_levels[l].C[b];
            const auto* next_idx = (l + 1 < last) ? &byte_levels[l + 1].index : nullptr;
            const uint8_t next_b = (l + 1 < last) ? ((val >> ((k_byte - 2 - l) * 8)) & 0xFF) : 0;
            start = bc + (start == 0 ? 0 : byte_levels[l].index.rank_prefetch_next(b, start, next_idx, next_b, bc));
        }

        const auto& lidx = byte_levels[last].index;
        if (cur_r - cur_l == 1) {
            if (lidx.access(cur_l) != b_last) return {1, 0};
            const size_type r_l = (cur_l > start) ? lidx.count_in_range(b_last, start, cur_l) : 0;
            return {r_l, r_l};
        }
        if (cur_r - start <= B_SIZE) {
            const size_type cnt = lidx.count_in_range(b_last, cur_l, cur_r);
            if (cnt == 0) return {1, 0};
            const size_type r_l = (cur_l > start) ? lidx.count_in_range(b_last, start, cur_l) : 0;
            return {r_l, r_l + cnt - 1};
        }
        if (start != cur_l) {
            lidx.prefetch_rank_at(b_last, start);
        }
        auto [rl, rr] = lidx.rank_pair(b_last, cur_l, cur_r);
        if (rl >= rr) return {1, 0};
        const size_type rs = (start == cur_l) ? rl : (start == 0 ? 0 : lidx.rank(b_last, start));
        return {rl - rs, rr - rs - 1};
    }

    inline uint32_t find_symbol_ge_no_rank(int l_byte, size_type l, size_type r, uint32_t min_target) const {
        if (__builtin_expect(min_target > 255, 0)) return 256;

        const auto& lvl = byte_levels[l_byte];
        size_type b_l = l / B_SIZE;
        size_type b_r = r / B_SIZE;

        if (b_l == b_r || b_l + 1 == b_r) {
            return lvl.index.simd_scan_min_ge(l, r, static_cast<uint8_t>(min_target));
        }

        uint32_t target_int = lvl.index.block_count(b_r, static_cast<uint8_t>(min_target)) -
                              lvl.index.block_count(b_l + 1, static_cast<uint8_t>(min_target));
        if (target_int > 0) return min_target;

        size_type left_tail_end = (b_l + 1) * B_SIZE - 1;
        size_type right_tail_start = b_r * B_SIZE;

        uint32_t v_left = lvl.index.simd_scan_min_ge(l, left_tail_end, static_cast<uint8_t>(min_target));
        if (v_left == min_target) return min_target;

        uint32_t v_right = lvl.index.simd_scan_min_ge(right_tail_start, r, static_cast<uint8_t>(min_target));
        if (v_right == min_target) return min_target;

        uint32_t v_tail = std::min(v_left, v_right);
        if (v_tail < 256 && v_tail == min_target + 1) return v_tail;

        uint32_t cand_limit = std::min(v_tail, 256U);
        uint32_t best_cand = (min_target + 1 < cand_limit)
                                 ? lvl.index.find_first_block_cand(b_l + 1, b_r, min_target + 1, cand_limit)
                                 : cand_limit;
        if (best_cand == cand_limit) best_cand = v_tail;
        return best_cand;
    }

    inline std::pair<uint8_t, std::pair<size_type, size_type>> find_first_symbol_ge(
        int l_byte, size_type l, size_type r, uint32_t min_target) const {
        if (min_target < 256 && (r / B_SIZE) <= (l / B_SIZE) + 1) {
            const uint8_t mt = static_cast<uint8_t>(min_target);
            byte_levels[l_byte].index.prefetch_block_meta(mt, l);
            if (l / B_SIZE != r / B_SIZE && (r - l) > 128) {
                byte_levels[l_byte].index.prefetch_block_meta(mt, r + 1);
            }
        }
        uint32_t best_b = find_symbol_ge_no_rank(l_byte, l, r, min_target);
        if (best_b < 256) {
            uint8_t b = static_cast<uint8_t>(best_b);
            const auto* next_idx = (l_byte + 1 < k_byte) ? &byte_levels[l_byte + 1].index : nullptr;
            auto [rl, rr] = byte_levels[l_byte].index.rank_pair_prefetch_data(
                b, l, r + 1, next_idx, byte_levels[l_byte].C[b]);
            return {b, {rl, rr}};
        }
        return {255, {0, 0}};
    }

    // Range minimum query: minimum value in [l..r]
    value_type range_minimum_query(size_type l, size_type r) const {
        if (l > r || l >= n) return 0;
        if (r >= n) r = n - 1;
        return range_min_from_level(0, l, r, 0);
    }

private:
    inline value_type extract_single_from(int d, size_type idx, value_type prefix) const {
        value_type res = prefix;
        for (int ld = d; ld < k_byte; ++ld) {
            uint8_t b = byte_levels[ld].index.access(idx);
            res = (res << 8) | b;
            if (ld + 1 < k_byte) {
                const uint64_t bc = byte_levels[ld].C[b];
                idx = bc + byte_levels[ld].index.rank_prefetch_data(b, idx, &byte_levels[ld + 1].index, bc);
            }
        }
        return res;
    }

    value_type range_min_from_level(int d, size_type l, size_type r, value_type prefix) const {
        if (l > r) return 0;
        value_type res = prefix;

        for (int l_byte = d; l_byte < k_byte; ++l_byte) {
            if (l == r) {
                return extract_single_from(l_byte, l, res);
            }
            if (l_byte + 1 == k_byte) {
                uint32_t min_b = find_symbol_ge_no_rank(l_byte, l, r, 0);
                return (min_b < 256) ? ((res << 8) | min_b) : 0;
            }
            auto [min_b, ranks] = find_first_symbol_ge(l_byte, l, r, 0);
            if (ranks.second <= ranks.first) return 0;
            res = (res << 8) | min_b;
            l = byte_levels[l_byte].C[min_b] + ranks.first;
            r = byte_levels[l_byte].C[min_b] + ranks.second - 1;
        }
        return res;
    }

    value_type range_next_value_helper(int d, value_type x, size_type l, size_type r, value_type prefix) const {
        if (l > r) return 0;
        if (d == static_cast<int>(total_levels)) return prefix;

        if (l == r) {
            value_type res = prefix;
            size_type idx = l;
            bool equal_so_far = true;
            for (int ld = d; ld < k_byte; ++ld) {
                uint8_t b = byte_levels[ld].index.access(idx);
                if (equal_so_far) {
                    uint8_t target_b = (x >> ((k_byte - 1 - ld) * 8)) & 0xFF;
                    if (b < target_b) return 0;
                    if (b > target_b) equal_so_far = false;
                }
                res = (res << 8) | b;
                if (ld + 1 < k_byte) {
                    const uint64_t bc = byte_levels[ld].C[b];
                    idx = bc + byte_levels[ld].index.rank_prefetch_data(b, idx, &byte_levels[ld + 1].index, bc);
                }
            }
            return res;
        }

        int l_byte = d;
        uint8_t target_b = (x >> ((k_byte - 1 - l_byte) * 8)) & 0xFF;
        if (l_byte + 1 == k_byte) {
            uint32_t sym = find_symbol_ge_no_rank(l_byte, l, r, target_b);
            return (sym < 256) ? ((prefix << 8) | sym) : 0;
        }

        auto [sym, ranks] = find_first_symbol_ge(l_byte, l, r, target_b);
        if (ranks.second <= ranks.first) return 0;

        if (sym == target_b) {
            size_type next_l = byte_levels[l_byte].C[target_b] + ranks.first;
            size_type next_r = byte_levels[l_byte].C[target_b] + ranks.second - 1;
            value_type ans = range_next_value_helper(d + 1, x, next_l, next_r, (prefix << 8) | target_b);
            if (ans != 0) return ans;

            if (target_b < 255) {
                auto [next_b, next_ranks] = find_first_symbol_ge(l_byte, l, r, static_cast<uint32_t>(target_b) + 1);
                if (next_ranks.second > next_ranks.first) {
                    size_type n_l = byte_levels[l_byte].C[next_b] + next_ranks.first;
                    size_type n_r = byte_levels[l_byte].C[next_b] + next_ranks.second - 1;
                    return range_min_from_level(d + 1, n_l, n_r, (prefix << 8) | next_b);
                }
            }
            return 0;
        } else {
            size_type next_l = byte_levels[l_byte].C[sym] + ranks.first;
            size_type next_r = byte_levels[l_byte].C[sym] + ranks.second - 1;
            return range_min_from_level(d + 1, next_l, next_r, (prefix << 8) | sym);
        }
    }

    struct WavefrontNode {
        size_type l;
        size_type r;
        value_type prefix;
        size_type start;
    };

    inline void compute_start_ranks(const ByteLevel& lvl, size_type st, size_type l,
                                    const uint8_t* syms, const uint32_t* rl, int k,
                                    uint32_t* st_r) const {
        if (st == 0) {
            for (int j = 0; j < k; ++j) st_r[j] = 0;
            return;
        }
        if (st == l) {
            for (int j = 0; j < k; ++j) st_r[j] = rl[j];
            return;
        }
        if (k == 1) {
            st_r[0] = lvl.index.rank(syms[0], st);
            return;
        }
        constexpr int eff_threshold =
            (ByteRank<B_SIZE, 65536>::default_multi_threshold < 16)
                ? ByteRank<B_SIZE, 65536>::default_multi_threshold
                : 16;
        if (k <= eff_threshold) {
            lvl.index.rank_multi_at(st, syms, k, st_r);
            return;
        }
        alignas(32) uint32_t st_all[256];
        lvl.index.rank_all_at(st, st_all);
        for (int j = 0; j < k; ++j) st_r[j] = st_all[syms[j]];
    }

    template <bool WithRanks, class Callback>
    bool emit_singleton(int d, size_type idx, value_type prefix, size_type start, Callback& cb) const {
        value_type val = prefix;
        size_type st = start;
        const int L = static_cast<int>(total_levels);
        for (int ld = d; ld < L; ++ld) {
            const auto& lvl = byte_levels[ld];
            const uint8_t b = lvl.index.access(idx);
            val = (val << 8) | b;
            if constexpr (!WithRanks) {
                if (ld + 1 < L) {
                    idx = lvl.C[b] + lvl.index.rank(b, idx);
                }
            } else {
                const uint64_t base_c = lvl.C[b];
                if (st == idx) {
                    const size_type r = (idx == 0) ? 0 : lvl.index.rank(b, idx);
                    idx = base_c + r;
                    st = idx;
                } else {
                    const size_type r_idx = lvl.index.rank(b, idx);
                    const size_type r_st = (st == 0) ? 0 : lvl.index.rank(b, st);
                    idx = base_c + r_idx;
                    st = base_c + r_st;
                }
            }
        }
        if constexpr (!WithRanks) {
            return cb(val);
        } else {
            const size_type r_l = (idx >= st) ? (idx - st) : 0;
            return cb(val, r_l, r_l);
        }
    }

    template <bool WithRanks, class Callback>
    bool for_each_value_wavefront(int d, const WavefrontNode* nodes, size_t cnt, Callback& cb) const {
        if (cnt == 0) return true;
        if (cnt == 1 && nodes[0].l == nodes[0].r) {
            return emit_singleton<WithRanks>(d, nodes[0].l, nodes[0].prefix, nodes[0].start, cb);
        }
        const auto& lvl = byte_levels[d];

        const size_t pf_meta_lead = std::min<size_t>(cnt, 8);
        const size_t pf_pay_lead = std::min<size_t>(cnt, 4);
        for (size_t i = 0; i < pf_meta_lead; ++i) lvl.index.prefetch_data_at(nodes[i].l);
        for (size_t i = 0; i < pf_pay_lead; ++i) {
            lvl.index.prefetch_payload_at(nodes[i].l, nodes[i].l != nodes[i].r);
            if constexpr (WithRanks) {
                if (nodes[i].start > 0 && nodes[i].start != nodes[i].l) {
                    lvl.index.prefetch_rank_endpoints(nodes[i].start, 0);
                }
            }
        }

        if (d + 1 == static_cast<int>(total_levels)) {
            uint8_t syms[256];
            uint32_t rl[256], rr[256], st_r[256];
            for (size_t i = 0; i < cnt; ++i) {
                if (i + 8 < cnt) lvl.index.prefetch_data_at(nodes[i + 8].l);
                if (i + 4 < cnt) {
                    lvl.index.prefetch_payload_at(nodes[i + 4].l, nodes[i + 4].l != nodes[i + 4].r);
                    if constexpr (WithRanks) {
                        if (nodes[i + 4].start > 0 && nodes[i + 4].start != nodes[i + 4].l) {
                            lvl.index.prefetch_rank_endpoints(nodes[i + 4].start, 0);
                        }
                    }
                }
                if constexpr (!WithRanks) {
                    if (nodes[i].l == nodes[i].r) {
                        if (!cb((nodes[i].prefix << 8) | lvl.index.access(nodes[i].l))) return false;
                    } else {
                        uint64_t present[4];
                        lvl.index.collect_present_bytes(nodes[i].l, nodes[i].r, present);
                        for (int word = 0; word < 4; ++word) {
                            uint64_t mask = present[word];
                            while (mask) {
                                const uint8_t b = static_cast<uint8_t>(word * 64 + __builtin_ctzll(mask));
                                mask &= mask - 1;
                                if (!cb((nodes[i].prefix << 8) | b)) return false;
                            }
                        }
                    }
                } else {
                    if (nodes[i].l == nodes[i].r) {
                        const uint8_t b = lvl.index.access(nodes[i].l);
                        const value_type val = (nodes[i].prefix << 8) | b;
                        const size_type r_l = (nodes[i].start == nodes[i].l)
                            ? 0
                            : [&]() -> size_type {
                                const size_type rl_val = lvl.index.rank(b, nodes[i].l);
                                const size_type st_val = (nodes[i].start == 0) ? 0 : lvl.index.rank(b, nodes[i].start);
                                return (rl_val >= st_val) ? (rl_val - st_val) : 0;
                            }();
                        if (!cb(val, r_l, r_l)) return false;
                    } else {
                        const int k = lvl.index.range_ranks(nodes[i].l, nodes[i].r, syms, rl, rr);
                        compute_start_ranks(lvl, nodes[i].start, nodes[i].l, syms, rl, k, st_r);
                        for (int j = 0; j < k; ++j) {
                            const uint8_t b = syms[j];
                            const value_type val = (nodes[i].prefix << 8) | b;
                            const size_type out_rl = (rl[j] >= st_r[j]) ? (rl[j] - st_r[j]) : 0;
                            const size_type rr_incl = rr[j] - 1;
                            const size_type out_rr = (rr_incl >= st_r[j]) ? (rr_incl - st_r[j]) : 0;
                            if (!cb(val, out_rl, out_rr)) return false;
                        }
                    }
                }
            }
            return true;
        }

        static constexpr size_t CHUNK = 32;
        WavefrontNode next_buf[CHUNK];
        size_t next_cnt = 0;
        auto flush = [&]() -> bool {
            if (next_cnt == 0) return true;
            const bool ok = for_each_value_wavefront<WithRanks>(d + 1, next_buf, next_cnt, cb);
            next_cnt = 0;
            return ok;
        };

        uint8_t syms[256];
        uint32_t rl[256], rr[256], st_r[256];
        for (size_t i = 0; i < cnt; ++i) {
            if (i + 8 < cnt) lvl.index.prefetch_data_at(nodes[i + 8].l);
            if (i + 4 < cnt) {
                lvl.index.prefetch_payload_at(nodes[i + 4].l, nodes[i + 4].l != nodes[i + 4].r);
                if constexpr (WithRanks) {
                    if (nodes[i + 4].start > 0 && nodes[i + 4].start != nodes[i + 4].l) {
                        lvl.index.prefetch_rank_endpoints(nodes[i + 4].start, 0);
                    }
                }
            }

            const size_type l = nodes[i].l;
            const size_type r = nodes[i].r;
            const value_type pref = nodes[i].prefix;
            const size_type st = nodes[i].start;
            if (l == r) {
                const uint8_t b = lvl.index.access(l);
                const size_type nl = lvl.C[b] + lvl.index.rank(b, l);
                size_type nst = 0;
                if constexpr (WithRanks) {
                    nst = (st == l) ? nl : (lvl.C[b] + (st == 0 ? 0 : lvl.index.rank(b, st)));
                }
                next_buf[next_cnt++] = {nl, nl, (pref << 8) | b, nst};
                if (next_cnt == CHUNK && !flush()) return false;
                continue;
            }
            const int k = lvl.index.range_ranks(l, r, syms, rl, rr);
            if constexpr (WithRanks) {
                compute_start_ranks(lvl, st, l, syms, rl, k, st_r);
            }
            for (int j = 0; j < k; ++j) {
                const uint8_t b = syms[j];
                const size_type nst = WithRanks ? (lvl.C[b] + st_r[j]) : 0;
                next_buf[next_cnt++] = {lvl.C[b] + rl[j], lvl.C[b] + rr[j] - 1, (pref << 8) | b, nst};
                if (next_cnt == CHUNK && !flush()) return false;
            }
        }
        return flush();
    }

    static inline uint32_t next_bit_ge(const uint64_t present[4], uint32_t min_target) {
        if (min_target >= 256) return 256;
        int word = static_cast<int>(min_target >> 6);
        uint64_t mask = present[word] & (~0ULL << (min_target & 63U));
        if (mask) return static_cast<uint32_t>(word * 64 + __builtin_ctzll(mask));
        for (int w = word + 1; w < 4; ++w) {
            if (present[w]) return static_cast<uint32_t>(w * 64 + __builtin_ctzll(present[w]));
        }
        return 256;
    }

    template <class Cache>
    inline uint32_t find_symbol_ge_cached(int d, size_type l, size_type r, uint32_t min_target, Cache& cache) const {
        if (min_target >= 256 || l > r) return 256;
        if ((cache.present_valid >> d) & 1U) {
            return next_bit_ge(cache.present_stack[d], min_target);
        }
        if ((cache.seen_mask >> d) & 1U) {
            byte_levels[d].index.collect_present_bytes(l, r, cache.present_stack[d]);
            cache.present_valid |= static_cast<uint8_t>(1U << d);
            return next_bit_ge(cache.present_stack[d], min_target);
        }
        cache.seen_mask |= static_cast<uint8_t>(1U << d);
        return find_symbol_ge_no_rank(d, l, r, min_target);
    }

    static inline void build_present_from_ranks(
        const uint32_t rl[256], const uint32_t rr[256], uint64_t pm[4]) noexcept {
        pm[0] = pm[1] = pm[2] = pm[3] = 0;
#if defined(BYTE_WM_USE_SSE4)
        for (int c = 0; c < 256; c += 4) {
            __m128i vl = _mm_load_si128(reinterpret_cast<const __m128i*>(rl + c));
            __m128i vr = _mm_load_si128(reinterpret_cast<const __m128i*>(rr + c));
            uint64_t m4 = (~static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vl, vr))))) & 0xFU;
            pm[c >> 6] |= (m4 << (c & 63));
        }
#elif defined(BYTE_WM_USE_AVX512)
        for (int c = 0; c < 256; c += 16) {
            __m512i vl = _mm512_load_si512(reinterpret_cast<const void*>(rl + c));
            __m512i vr = _mm512_load_si512(reinterpret_cast<const void*>(rr + c));
            uint64_t m16 = static_cast<uint64_t>(_mm512_cmpneq_epi32_mask(vl, vr));
            pm[c >> 6] |= (m16 << (c & 63));
        }
#else
        for (int c = 0; c < 256; c += 8) {
            __m256i vl = _mm256_load_si256(reinterpret_cast<const __m256i*>(rl + c));
            __m256i vr = _mm256_load_si256(reinterpret_cast<const __m256i*>(rr + c));
            uint64_t m8 = (~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vl, vr))))) & 0xFFU;
            pm[c >> 6] |= (m8 << (c & 63));
        }
#endif
    }

    template <class Cache>
    inline std::pair<uint8_t, std::pair<size_type, size_type>> find_first_symbol_ge_cached(
        int d, size_type l, size_type r, uint32_t min_target, Cache& cache) const {
        if (min_target >= 256 || l > r) return {255, {0, 0}};

        if ((cache.ranks_valid >> d) & 1U) {
            uint32_t best_b = next_bit_ge(cache.present_stack[d], min_target);
            if (best_b < 256) {
                uint8_t b = static_cast<uint8_t>(best_b);
                uint64_t rl = cache.rl_stack[d][b];
                uint64_t rr = cache.rr_stack[d][b];
                if (d + 1 < k_byte) {
                    byte_levels[d + 1].index.prefetch_data_at(byte_levels[d].C[b] + rl);
                }
                return {b, {rl, rr}};
            }
            return {255, {0, 0}};
        }

        if ((cache.seen_mask >> d) & 1U) {
            // Multi-block interval: collect_present_bytes already reads all 256 block counts,
            // so upgrading to rank_pair_all amortizes immediately.
            // Short (<= 2 block) interval: keep lightweight present-bitmask + single rank_pair.
            if ((r / B_SIZE) > (l / B_SIZE) + 1) {
                uint32_t* rl_all = cache.rl_stack[d];
                uint32_t* rr_all = cache.rr_stack[d];
                byte_levels[d].index.rank_pair_all(l, r + 1, rl_all, rr_all);
                build_present_from_ranks(rl_all, rr_all, cache.present_stack[d]);
                cache.present_valid |= static_cast<uint8_t>(1U << d);
                cache.ranks_valid |= static_cast<uint8_t>(1U << d);
                uint32_t best_b = next_bit_ge(cache.present_stack[d], min_target);
                if (best_b < 256) {
                    uint8_t b = static_cast<uint8_t>(best_b);
                    if (d + 1 < k_byte) {
                        byte_levels[d + 1].index.prefetch_data_at(byte_levels[d].C[b] + rl_all[b]);
                    }
                    return {b, {rl_all[b], rr_all[b]}};
                }
                return {255, {0, 0}};
            }
            uint32_t best_b = find_symbol_ge_cached(d, l, r, min_target, cache);
            if (best_b < 256) {
                uint8_t b = static_cast<uint8_t>(best_b);
                const auto* next_idx = (d + 1 < k_byte) ? &byte_levels[d + 1].index : nullptr;
                auto [rl, rr] = byte_levels[d].index.rank_pair_prefetch_data(
                    b, l, r + 1, next_idx, byte_levels[d].C[b]);
                return {b, {rl, rr}};
            }
            return {255, {0, 0}};
        }

        cache.seen_mask |= static_cast<uint8_t>(1U << d);
        return find_first_symbol_ge(d, l, r, min_target);
    }

    template <class Cache>
    value_type range_min_from_level_cached(int d, size_type l, size_type r, value_type prefix, Cache& cache) const {
        if (l > r) return 0;
        value_type res = prefix;
        for (int l_byte = d; l_byte < k_byte; ++l_byte) {
            uint8_t keep = static_cast<uint8_t>((1U << l_byte) - 1U);
            cache.seen_mask &= keep;
            cache.present_valid &= keep;
            cache.ranks_valid &= keep;
            cache.l_stack[l_byte] = l;
            cache.r_stack[l_byte] = r;
            if (l == r) {
                size_type idx = l;
                for (int ld = l_byte; ld < k_byte; ++ld) {
                    cache.l_stack[ld] = idx;
                    cache.r_stack[ld] = idx;
                    uint8_t b = byte_levels[ld].index.access(idx);
                    res = (res << 8) | b;
                    if (ld + 1 < k_byte) {
                        const uint64_t bc = byte_levels[ld].C[b];
                        idx = bc + byte_levels[ld].index.rank_prefetch_data(b, idx, &byte_levels[ld + 1].index, bc);
                    }
                }
                return res;
            }
            if (l_byte + 1 == k_byte) {
                uint32_t min_b = find_symbol_ge_cached(l_byte, l, r, 0, cache);
                return (min_b < 256) ? ((res << 8) | min_b) : 0;
            }
            auto [min_b, ranks] = find_first_symbol_ge_cached(l_byte, l, r, 0, cache);
            if (ranks.second <= ranks.first) return 0;
            res = (res << 8) | min_b;
            l = byte_levels[l_byte].C[min_b] + ranks.first;
            r = byte_levels[l_byte].C[min_b] + ranks.second - 1;
        }
        return res;
    }

    template <class Cache>
    value_type range_next_value_helper_cached(int d, value_type x, size_type l, size_type r, value_type prefix, Cache& cache) const {
        if (l > r) return 0;
        if (d == static_cast<int>(total_levels)) return prefix;
        cache.l_stack[d] = l;
        cache.r_stack[d] = r;

        if (l == r) {
            value_type res = prefix;
            size_type idx = l;
            bool equal_so_far = true;
            for (int ld = d; ld < k_byte; ++ld) {
                cache.l_stack[ld] = idx;
                cache.r_stack[ld] = idx;
                uint8_t b = byte_levels[ld].index.access(idx);
                if (equal_so_far) {
                    uint8_t target_b = (x >> ((k_byte - 1 - ld) * 8)) & 0xFF;
                    if (b < target_b) return 0;
                    if (b > target_b) equal_so_far = false;
                }
                res = (res << 8) | b;
                if (ld + 1 < k_byte) {
                    const uint64_t bc = byte_levels[ld].C[b];
                    idx = bc + byte_levels[ld].index.rank_prefetch_data(b, idx, &byte_levels[ld + 1].index, bc);
                }
            }
            return res;
        }

        int l_byte = d;
        uint8_t target_b = (x >> ((k_byte - 1 - l_byte) * 8)) & 0xFF;
        if (l_byte + 1 == k_byte) {
            uint32_t sym = find_symbol_ge_cached(l_byte, l, r, target_b, cache);
            return (sym < 256) ? ((prefix << 8) | sym) : 0;
        }

        auto [sym, ranks] = find_first_symbol_ge_cached(l_byte, l, r, target_b, cache);
        if (ranks.second <= ranks.first) return 0;

        if (sym == target_b) {
            size_type next_l = byte_levels[l_byte].C[target_b] + ranks.first;
            size_type next_r = byte_levels[l_byte].C[target_b] + ranks.second - 1;
            if (!((cache.seen_mask >> (d + 1)) & 1U) || cache.l_stack[d + 1] != next_l || cache.r_stack[d + 1] != next_r) {
                uint8_t keep = static_cast<uint8_t>((1U << (d + 1)) - 1U);
                cache.seen_mask &= keep;
                cache.present_valid &= keep;
                cache.ranks_valid &= keep;
            }
            value_type ans = range_next_value_helper_cached(d + 1, x, next_l, next_r, (prefix << 8) | target_b, cache);
            if (ans != 0) return ans;

            if (target_b < 255) {
                auto [next_b, next_ranks] = find_first_symbol_ge_cached(l_byte, l, r, static_cast<uint32_t>(target_b) + 1, cache);
                if (next_ranks.second > next_ranks.first) {
                    size_type n_l = byte_levels[l_byte].C[next_b] + next_ranks.first;
                    size_type n_r = byte_levels[l_byte].C[next_b] + next_ranks.second - 1;
                    return range_min_from_level_cached(d + 1, n_l, n_r, (prefix << 8) | next_b, cache);
                }
            }
            return 0;
        } else {
            size_type next_l = byte_levels[l_byte].C[sym] + ranks.first;
            size_type next_r = byte_levels[l_byte].C[sym] + ranks.second - 1;
            return range_min_from_level_cached(d + 1, next_l, next_r, (prefix << 8) | sym, cache);
        }
    }

public:
    template <class Cache>
    value_type range_minimum_query(size_type l, size_type r, Cache& cache) const {
        cache.seen_mask = 0;
        cache.present_valid = 0;
        cache.ranks_valid = 0;
        if (cache.start_wm != this) {
            cache.start_wm = this;
            cache.start_cached_val = 0;
            cache.start_all_valid = 0;
            for (int j = 0; j < 8; ++j) cache.start_visit_cnt[j] = 0;
        }
        if (l > r || l >= n) {
            cache.cached_ans = 0;
            return 0;
        }
        if (r >= n) r = n - 1;
        value_type ans = range_min_from_level_cached(0, l, r, 0, cache);
        cache.cached_ans = ans;
        return ans;
    }

    // Range next value: smallest value >= x in [l..r]
    value_type range_next_value(value_type x, size_type l, size_type r) const {
        if (l > r || l >= n || x > max_val) return 0;
        if (r >= n) r = n - 1;
        return range_next_value_helper(0, x, l, r, 0);
    }

    // Prefix-cached range next value for monotonic/clustered consecutive leaps on [l..r]
    template <class Cache>
    value_type range_next_value(value_type x, size_type l, size_type r, Cache& cache) const {
        if (l > r || l >= n || x > max_val) {
            cache.cached_ans = 0;
            cache.seen_mask = 0;
            cache.present_valid = 0;
            cache.ranks_valid = 0;
            return 0;
        }
        if (r >= n) r = n - 1;

        const int max_d = static_cast<int>(k_byte) - 1;
        int start_d = 0;
        value_type prefix = 0;
        if (cache.cached_ans != 0) {
            while (start_d < max_d) {
                int shift = (k_byte - 1 - start_d) * 8;
                uint8_t bx = (x >> shift) & 0xFF;
                uint8_t bc = (cache.cached_ans >> shift) & 0xFF;
                if (bx != bc) break;
                prefix = (prefix << 8) | bx;
                ++start_d;
            }
        } else {
            cache.seen_mask = 0;
            cache.present_valid = 0;
            cache.ranks_valid = 0;
            cache.l_stack[0] = l;
            cache.r_stack[0] = r;
        }

        value_type ans = 0;
        if (cache.cached_ans != 0 && cache.l_stack[start_d] == cache.r_stack[start_d]) {
            ans = (x <= cache.cached_ans) ? cache.cached_ans : 0;
        } else {
            ans = range_next_value_helper_cached(
                start_d, x, cache.l_stack[start_d], cache.r_stack[start_d], prefix, cache);
        }
        if (ans == 0 && start_d > 0) {
            for (int d = start_d - 1; d >= 0; --d) {
                int shift = (k_byte - 1 - d) * 8;
                uint8_t target_b = (x >> shift) & 0xFF;
                if (target_b < 255) {
                    auto [next_b, next_ranks] = find_first_symbol_ge_cached(
                        d, cache.l_stack[d], cache.r_stack[d], static_cast<uint32_t>(target_b) + 1, cache);
                    if (next_ranks.second > next_ranks.first) {
                        size_type n_l = byte_levels[d].C[next_b] + next_ranks.first;
                        size_type n_r = byte_levels[d].C[next_b] + next_ranks.second - 1;
                        value_type up_prefix = x >> (shift + 8);
                        ans = range_min_from_level_cached(d + 1, n_l, n_r, (up_prefix << 8) | next_b, cache);
                        break;
                    }
                }
            }
        }

        cache.cached_ans = ans;
        return ans;
    }

    // Batch-interleaved range_next_value across K independent (wm, l, r) intervals
    static void range_next_value_batch(
        const byte_wm* const* wms,
        const size_type* ls,
        const size_type* rs,
        value_type x,
        value_type* out,
        size_t K) {
        struct State {
            size_type cur_l = 0;
            size_type cur_r = 0;
            value_type prefix = 0;
            uint64_t bt_mask = 0;
            size_type bt_l[8]{};
            size_type bt_r[8]{};
            value_type bt_prefix[8]{};
            int d = 0;
            bool min_mode = false;
            bool done = false;
        };

        State stack_st[32];
        std::vector<State> heap_st;
        State* st = stack_st;
        if (K > 32) {
            heap_st.resize(K);
            st = heap_st.data();
        }
        size_t remaining = 0;

        for (size_t i = 0; i < K; ++i) {
            const byte_wm* wm = wms[i];
            size_type l = ls[i];
            size_type r = rs[i];
            if (!wm || l > r || l >= wm->n || x > wm->max_val) {
                out[i] = 0;
                st[i].done = true;
            } else {
                if (r >= wm->n) r = wm->n - 1;
                st[i].cur_l = l;
                st[i].cur_r = r;
                st[i].d = 0;
                st[i].prefix = 0;
                st[i].bt_mask = 0;
                st[i].min_mode = false;
                st[i].done = false;
                ++remaining;
                wm->byte_levels[0].index.prefetch_data_at(l);
                wm->byte_levels[0].index.prefetch_data_at(r);
            }
        }

        while (remaining > 0) {
            for (size_t i = 0; i < K; ++i) {
                if (st[i].done) continue;
                const byte_wm* wm = wms[i];
                State& s = st[i];
                const int kb = wm->k_byte;

                if (s.cur_l == s.cur_r) {
                    size_type idx = s.cur_l;
                    value_type res = s.prefix;
                    bool equal_so_far = !s.min_mode;
                    bool ok = true;
                    for (int ld = s.d; ld < kb; ++ld) {
                        uint8_t b = wm->byte_levels[ld].index.access(idx);
                        if (equal_so_far) {
                            uint8_t target_b = (x >> ((kb - 1 - ld) * 8)) & 0xFF;
                            if (b < target_b) {
                                ok = false;
                                break;
                            }
                            if (b > target_b) equal_so_far = false;
                        }
                        res = (res << 8) | b;
                        if (ld + 1 < kb) {
                            idx = wm->byte_levels[ld].C[b] + wm->byte_levels[ld].index.rank(b, idx);
                        }
                    }
                    if (ok) {
                        out[i] = res;
                        s.done = true;
                        --remaining;
                        continue;
                    }
                    // Backtrack
                    if (s.bt_mask == 0) {
                        out[i] = 0;
                        s.done = true;
                        --remaining;
                        continue;
                    }
                    int bd = 63 - __builtin_clzll(s.bt_mask);
                    s.bt_mask &= ~(1ULL << bd);
                    s.d = bd;
                    s.cur_l = s.bt_l[bd];
                    s.cur_r = s.bt_r[bd];
                    s.prefix = s.bt_prefix[bd];
                    s.min_mode = true;
                    uint8_t tgt_plus_1 = static_cast<uint8_t>(((x >> ((kb - 1 - bd) * 8)) & 0xFF) + 1);
                    auto [nb, nr] = wm->find_first_symbol_ge(bd, s.cur_l, s.cur_r, tgt_plus_1);
                    if (nr.second <= nr.first) {
                        // Continue backtracking in next outer iteration by setting empty? Handle inline:
                        out[i] = wm->range_next_value_helper(bd + 1, x, 1, 0, 0); // returns 0; check bt_mask
                        // Re-enter backtrack loop cleanly:
                        while (true) {
                            if (s.bt_mask == 0) {
                                out[i] = 0;
                                s.done = true;
                                --remaining;
                                break;
                            }
                            bd = 63 - __builtin_clzll(s.bt_mask);
                            s.bt_mask &= ~(1ULL << bd);
                            uint8_t tb = static_cast<uint8_t>(((x >> ((kb - 1 - bd) * 8)) & 0xFF) + 1);
                            auto [nb2, nr2] = wm->find_first_symbol_ge(bd, s.bt_l[bd], s.bt_r[bd], tb);
                            if (nr2.second > nr2.first) {
                                s.d = bd + 1;
                                s.cur_l = wm->byte_levels[bd].C[nb2] + nr2.first;
                                s.cur_r = wm->byte_levels[bd].C[nb2] + nr2.second - 1;
                                s.prefix = (s.bt_prefix[bd] << 8) | nb2;
                                s.min_mode = true;
                                if (s.d < kb) {
                                    wm->byte_levels[s.d].index.prefetch_data_at(s.cur_l);
                                    wm->byte_levels[s.d].index.prefetch_data_at(s.cur_r);
                                }
                                break;
                            }
                        }
                    } else {
                        s.d = bd + 1;
                        s.cur_l = wm->byte_levels[bd].C[nb] + nr.first;
                        s.cur_r = wm->byte_levels[bd].C[nb] + nr.second - 1;
                        s.prefix = (s.bt_prefix[bd] << 8) | nb;
                        s.min_mode = true;
                        if (s.d < kb) {
                            wm->byte_levels[s.d].index.prefetch_data_at(s.cur_l);
                            wm->byte_levels[s.d].index.prefetch_data_at(s.cur_r);
                        }
                    }
                    continue;
                }

                uint8_t tgt = s.min_mode ? 0 : static_cast<uint8_t>((x >> ((kb - 1 - s.d) * 8)) & 0xFF);
                if (s.d + 1 == kb) {
                    uint32_t sym = wm->find_symbol_ge_no_rank(s.d, s.cur_l, s.cur_r, tgt);
                    if (sym < 256) {
                        out[i] = (s.prefix << 8) | sym;
                        s.done = true;
                        --remaining;
                        continue;
                    }
                    while (true) {
                        if (s.bt_mask == 0) {
                            out[i] = 0;
                            s.done = true;
                            --remaining;
                            break;
                        }
                        int bd = 63 - __builtin_clzll(s.bt_mask);
                        s.bt_mask &= ~(1ULL << bd);
                        uint8_t tb = static_cast<uint8_t>(((x >> ((kb - 1 - bd) * 8)) & 0xFF) + 1);
                        auto [nb2, nr2] = wm->find_first_symbol_ge(bd, s.bt_l[bd], s.bt_r[bd], tb);
                        if (nr2.second > nr2.first) {
                            s.d = bd + 1;
                            s.cur_l = wm->byte_levels[bd].C[nb2] + nr2.first;
                            s.cur_r = wm->byte_levels[bd].C[nb2] + nr2.second - 1;
                            s.prefix = (s.bt_prefix[bd] << 8) | nb2;
                            s.min_mode = true;
                            if (s.d < kb) {
                                wm->byte_levels[s.d].index.prefetch_data_at(s.cur_l);
                                wm->byte_levels[s.d].index.prefetch_data_at(s.cur_r);
                            }
                            break;
                        }
                    }
                    continue;
                }

                auto [sym, ranks] = wm->find_first_symbol_ge(s.d, s.cur_l, s.cur_r, tgt);
                if (ranks.second <= ranks.first) {
                    while (true) {
                        if (s.bt_mask == 0) {
                            out[i] = 0;
                            s.done = true;
                            --remaining;
                            break;
                        }
                        int bd = 63 - __builtin_clzll(s.bt_mask);
                        s.bt_mask &= ~(1ULL << bd);
                        uint8_t tb = static_cast<uint8_t>(((x >> ((kb - 1 - bd) * 8)) & 0xFF) + 1);
                        auto [nb2, nr2] = wm->find_first_symbol_ge(bd, s.bt_l[bd], s.bt_r[bd], tb);
                        if (nr2.second > nr2.first) {
                            s.d = bd + 1;
                            s.cur_l = wm->byte_levels[bd].C[nb2] + nr2.first;
                            s.cur_r = wm->byte_levels[bd].C[nb2] + nr2.second - 1;
                            s.prefix = (s.bt_prefix[bd] << 8) | nb2;
                            s.min_mode = true;
                            if (s.d < kb) {
                                wm->byte_levels[s.d].index.prefetch_data_at(s.cur_l);
                                wm->byte_levels[s.d].index.prefetch_data_at(s.cur_r);
                            }
                            break;
                        }
                    }
                    continue;
                }

                if (!s.min_mode && sym == tgt && tgt < 255) {
                    s.bt_l[s.d] = s.cur_l;
                    s.bt_r[s.d] = s.cur_r;
                    s.bt_prefix[s.d] = s.prefix;
                    s.bt_mask |= (1ULL << s.d);
                }
                if (s.min_mode || sym > tgt) s.min_mode = true;
                s.cur_l = wm->byte_levels[s.d].C[sym] + ranks.first;
                s.cur_r = wm->byte_levels[s.d].C[sym] + ranks.second - 1;
                s.prefix = (s.prefix << 8) | sym;
                ++s.d;
                if (s.d < kb) {
                    wm->byte_levels[s.d].index.prefetch_data_at(s.cur_l);
                    wm->byte_levels[s.d].index.prefetch_data_at(s.cur_r);
                }
            }
        }
    }

    // Batch-interleaved backward_step across K independent (wm, l, r, val) queries
    static void backward_step_batch(
        const byte_wm* const* wms,
        const size_type* ls,
        const size_type* rs,
        const value_type* vals,
        std::pair<size_type, size_type>* out,
        size_t K) {
        struct BState {
            size_type cur_l = 0;
            size_type cur_r = 0; // exclusive
            size_type start = 0;
            bool done = false;
        };

        BState stack_st[32];
        std::vector<BState> heap_st;
        BState* st = stack_st;
        if (K > 32) {
            heap_st.resize(K);
            st = heap_st.data();
        }

        int max_kb = 0;
        for (size_t i = 0; i < K; ++i) {
            const byte_wm* wm = wms[i];
            size_type l = ls[i];
            size_type r = rs[i];
            value_type v = vals[i];
            if (!wm || l > r || l >= wm->n || v > wm->max_val) {
                out[i] = {1, 0};
                st[i].done = true;
            } else {
                if (r >= wm->n) r = wm->n - 1;
                st[i].cur_l = l;
                st[i].cur_r = r + 1;
                st[i].start = 0;
                st[i].done = false;
                if (wm->k_byte > max_kb) max_kb = wm->k_byte;
            }
        }

        constexpr size_t PF_LEAD = 3;
        auto prefetch_item = [&](int lvl_idx, size_t idx) {
            if (st[idx].done) return;
            const byte_wm* wm = wms[idx];
            if (lvl_idx >= wm->k_byte) return;
            const uint8_t byte = (vals[idx] >> ((wm->k_byte - 1 - lvl_idx) * 8)) & 0xFF;
            const auto& rank_idx = wm->byte_levels[lvl_idx].index;
            rank_idx.prefetch_rank_t0(byte, st[idx].cur_l);
            if (st[idx].cur_l / B_SIZE != (st[idx].cur_r - 1) / B_SIZE && (st[idx].cur_r - st[idx].cur_l) > 128) {
                rank_idx.prefetch_rank_t0(byte, st[idx].cur_r);
            }
            if (st[idx].start != 0 && st[idx].start != st[idx].cur_l) {
                rank_idx.prefetch_rank_t0(byte, st[idx].start);
            }
        };

        for (int l = 0; l < max_kb; ++l) {
            const size_t init_pf = std::min(K, PF_LEAD);
            for (size_t i = 0; i < init_pf; ++i) prefetch_item(l, i);
            for (size_t i = 0; i < K; ++i) {
                if (i + PF_LEAD < K) prefetch_item(l, i + PF_LEAD);
                if (st[i].done) continue;
                const byte_wm* wm = wms[i];
                if (l >= wm->k_byte) continue;
                const uint8_t byte = (vals[i] >> ((wm->k_byte - 1 - l) * 8)) & 0xFF;
                const uint64_t base_c = wm->byte_levels[l].C[byte];
                const size_type prev_l = st[i].cur_l;
                auto [rl, rr] = wm->byte_levels[l].index.rank_pair(byte, st[i].cur_l, st[i].cur_r);
                if (rl >= rr) {
                    out[i] = {1, 0};
                    st[i].done = true;
                    continue;
                }
                st[i].cur_l = base_c + rl;
                st[i].cur_r = base_c + rr;
                if (st[i].start == prev_l) {
                    st[i].start = st[i].cur_l;
                } else {
                    st[i].start = base_c + (st[i].start == 0 ? 0 : wm->byte_levels[l].index.rank(byte, st[i].start));
                }
            }
        }

        for (size_t i = 0; i < K; ++i) {
            if (st[i].done) continue;
            size_type r_l = (st[i].cur_l >= st[i].start) ? (st[i].cur_l - st[i].start) : 0;
            size_type r_r = (st[i].cur_r >= st[i].start) ? (st[i].cur_r - st[i].start) : 0;
            out[i] = {r_l, r_r - 1};
        }
    }

    // Stream all distinct values in [l..r] in ascending order via compile-time callback
    template <class Callback>
    bool for_each_value_in_range(size_type l, size_type r, Callback&& cb) const {
        if (l > r || l >= n) return true;
        if (r >= n) r = n - 1;
        if (l == r) return emit_singleton<false>(0, l, 0, 0, cb);
        const WavefrontNode root{l, r, 0, 0};
        return for_each_value_wavefront<false>(0, &root, 1, cb);
    }

    // Stream all distinct values in [l..r] in ascending order along with each value's
    // exact backward_step rank pair [r_l, r_r] (inclusive)
    template <class Callback>
    bool for_each_value_in_range_with_ranks(size_type l, size_type r, Callback&& cb) const {
        if (l > r || l >= n) return true;
        if (r >= n) r = n - 1;
        if (l == r) return emit_singleton<true>(0, l, 0, 0, cb);
        const WavefrontNode root{l, r, 0, 0};
        return for_each_value_wavefront<true>(0, &root, 1, cb);
    }

    // All distinct values in [l..r] in ascending order
    std::vector<value_type> all_values_in_range(size_type l, size_type r) const {
        std::vector<value_type> res;
        for_each_value_in_range(l, r, [&res](value_type v) {
            res.push_back(v);
            return true;
        });
        return res;
    }

    // Serialization utilities
    template <class T>
    static size_type write_pod(const T& val, std::ostream& out) {
        out.write(reinterpret_cast<const char*>(&val), sizeof(T));
        return sizeof(T);
    }

    template <class T>
    static void read_pod(T& val, std::istream& in) {
        in.read(reinterpret_cast<char*>(&val), sizeof(T));
    }

    template <class T, class Alloc>
    static size_type write_vec(const std::vector<T, Alloc>& vec, std::ostream& out) {
        size_type written_bytes = 0;
        size_t sz = vec.size();
        written_bytes += write_pod(sz, out);
        if (sz > 0) {
            out.write(reinterpret_cast<const char*>(vec.data()), sz * sizeof(T));
            written_bytes += sz * sizeof(T);
        }
        return written_bytes;
    }

    template <class T, class Alloc>
    static void read_vec(std::vector<T, Alloc>& vec, std::istream& in) {
        size_t sz = 0;
        read_pod(sz, in);
        vec.resize(sz);
        if (sz > 0) {
            in.read(reinterpret_cast<char*>(vec.data()), sz * sizeof(T));
        }
    }

    size_type serialize(std::ostream& out) const {
        size_type written_bytes = 0;
        written_bytes += write_pod(n, out);
        written_bytes += write_pod(w, out);
        written_bytes += write_pod(k_byte, out);
        written_bytes += write_pod(max_val, out);

        for (int l = 0; l < k_byte; ++l) {
            if constexpr (std::is_same_v<ByteRank<B_SIZE, 65536>, detail::PlainByteRank<B_SIZE, 65536>>) {
                written_bytes += write_pod(byte_levels[l].index.n, out);
                written_bytes += write_vec(byte_levels[l].index.data, out);
                written_bytes += write_vec(byte_levels[l].C, out);
                written_bytes += write_vec(byte_levels[l].index.superblocks, out);
                written_bytes += write_vec(byte_levels[l].index.blocks, out);
            } else {
                written_bytes += write_vec(byte_levels[l].C, out);
                written_bytes += byte_levels[l].index.serialize(out);
            }
        }

        return written_bytes;
    }

    void load(std::istream& in) {
        read_pod(n, in);
        read_pod(w, in);
        read_pod(k_byte, in);
        read_pod(max_val, in);
        total_levels = max_level = k_byte;

        byte_levels.resize(k_byte);
        for (int l = 0; l < k_byte; ++l) {
            if constexpr (std::is_same_v<ByteRank<B_SIZE, 65536>, detail::PlainByteRank<B_SIZE, 65536>>) {
                read_pod(byte_levels[l].index.n, in);
                read_vec(byte_levels[l].index.data, in);
                read_vec(byte_levels[l].C, in);
                read_vec(byte_levels[l].index.superblocks, in);
                read_vec(byte_levels[l].index.blocks, in);
            } else {
                read_vec(byte_levels[l].C, in);
                byte_levels[l].index.load(in);
            }
        }
    }

    size_type size_in_bytes() const {
        size_type total = sizeof(*this);
        for (const auto& lvl : byte_levels) {
            total += lvl.index.space_bytes();
            total += lvl.C.size() * sizeof(uint64_t);
            total += sizeof(ByteLevel);
        }
        return total;
    }

    node_type root() const { return {0, n, 0, 0}; }
    bool is_leaf(const node_type& v) const { return v.level >= max_level; }
};

template <size_t B_SIZE = 2048>
using compressed_byte_wm = byte_wm<B_SIZE, detail::CompressedByteRank>;

} // namespace byte_wm

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif // BYTE_WM_BYTE_WM_HPP
