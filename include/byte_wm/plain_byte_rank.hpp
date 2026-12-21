/*
 * plain_byte_rank.hpp
 *
 * Plain Byte Rank Index with 2-level sampling (Superblock/Block)
 * and SIMD scanning.
 */

#ifndef BYTE_WM_PLAIN_BYTE_RANK_HPP
#define BYTE_WM_PLAIN_BYTE_RANK_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <utility>
#include <vector>

#include <byte_wm/serialization.hpp>
#include <byte_wm/simd/simd_kernels.hpp>
#include <byte_wm/util/byte_rank_utils.hpp>
#include <byte_wm/util/huge_page_allocator.hpp>

#if defined(__GNUC__) || defined(__clang__)
#define BYTE_WM_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define BYTE_WM_ALWAYS_INLINE inline
#endif

#include <byte_wm/simd/target_push.hpp>

namespace byte_wm::detail {

template <size_t B_SIZE = 2048, size_t S_SIZE = 65536>
class PlainByteRank {
private:
    static BYTE_WM_ALWAYS_INLINE uint32_t count_bytes(const uint8_t* ptr, size_t len, uint8_t c) {
        return simd::count_bytes(ptr, len, c);
    }
    static BYTE_WM_ALWAYS_INLINE void pack_seen_mask(const uint8_t seen[256], uint64_t present[4]) {
        simd::pack_seen_mask(seen, present);
    }

public:
    static constexpr int default_multi_threshold = 12;
    struct Superblock { uint32_t count[256]; };
    struct Block { uint16_t count[256]; };

    size_t n = 0;
    std::vector<uint8_t, HugePageAllocator<uint8_t>> data;
    std::vector<Superblock, HugePageAllocator<Superblock>> superblocks;
    std::vector<Block, HugePageAllocator<Block>> blocks;

    void build(const std::vector<uint8_t>& input) {
        n = input.size();
        data.resize(n + 64, 0);
        if (n > 0) std::memcpy(data.data(), input.data(), n);

        size_t num_sb = (n + S_SIZE - 1) / S_SIZE;
        size_t num_b = (n + B_SIZE - 1) / B_SIZE;
        superblocks.resize(num_sb + 2);
        blocks.resize(num_b + 2);

        std::vector<uint32_t> running(256, 0);
        std::vector<uint32_t> sb_start(256, 0);

        for (size_t i = 0; i < n; ++i) {
            if (i % S_SIZE == 0) {
                size_t sb_idx = i / S_SIZE;
                for (int c = 0; c < 256; ++c) {
                    superblocks[sb_idx].count[c] = running[c];
                    sb_start[c] = running[c];
                }
            }
            if (i % B_SIZE == 0) {
                size_t b_idx = i / B_SIZE;
                for (int c = 0; c < 256; ++c) {
                    blocks[b_idx].count[c] = static_cast<uint16_t>(running[c] - sb_start[c]);
                }
            }
            running[data[i]]++;
        }
        for (int c = 0; c < 256; ++c) superblocks[num_sb].count[c] = running[c];
        size_t final_b = (n + B_SIZE - 1) / B_SIZE;
        for (int c = 0; c < 256; ++c) {
            blocks[final_b].count[c] = static_cast<uint16_t>(running[c] - superblocks[final_b * B_SIZE / S_SIZE].count[c]);
        }
    }

    inline uint8_t access(size_t idx) const {
        return data[idx];
    }

    template <bool PrefetchCur, class OnBase>
    inline uint32_t rank_impl(uint8_t c, size_t idx, OnBase&& on_base) const {
        if (__builtin_expect(idx == 0, 0)) return 0;
        if (__builtin_expect(idx > n, 0)) idx = n;

        const size_t b_idx = idx / B_SIZE;
        const size_t block_start = b_idx * B_SIZE;
        const size_t offset = idx - block_start;

        if (offset > B_SIZE / 2 && (b_idx + 1) * B_SIZE <= n) {
            const uint8_t* ptr = data.data() + idx;
            if constexpr (PrefetchCur) {
                __builtin_prefetch(ptr, 0, 1);
                __builtin_prefetch(ptr + 64, 0, 1);
            }
            const size_t next_b = b_idx + 1;
            const size_t next_pos = next_b * B_SIZE;
            const uint32_t total = superblocks[next_pos / S_SIZE].count[c] + blocks[next_b].count[c];
            on_base(total);
            return total - count_bytes(ptr, next_pos - idx, c);
        }

        const uint8_t* ptr = data.data() + block_start;
        if constexpr (PrefetchCur) {
            __builtin_prefetch(ptr, 0, 1);
            __builtin_prefetch(ptr + 64, 0, 1);
        }
        const uint32_t total = superblocks[idx / S_SIZE].count[c] + blocks[b_idx].count[c];
        on_base(total);
        return total + count_bytes(ptr, offset, c);
    }

    inline uint32_t rank(uint8_t c, size_t idx) const {
        return rank_impl<true>(c, idx, [](uint32_t) {});
    }

    inline uint32_t rank_prefetch_next(
        uint8_t c, size_t idx,
        const PlainByteRank* next_idx, uint8_t next_c, uint64_t cur_C) const {
        return rank_impl<false>(c, idx, [&](uint32_t total) {
            if (next_idx) {
                const uint64_t est = cur_C + total;
                if (est <= next_idx->n) {
                    next_idx->prefetch_rank_at(next_c, static_cast<size_t>(est));
                }
            }
        });
    }

    inline uint32_t rank_prefetch_data(
        uint8_t c, size_t idx, const PlainByteRank* next_idx, uint64_t cur_C) const {
        return rank_impl<false>(c, idx, [&](uint32_t total) {
            if (next_idx) {
                const uint64_t est = cur_C + total;
                if (est <= next_idx->n) {
                    __builtin_prefetch(next_idx->data.data() + est, 0, 1);
                    __builtin_prefetch(next_idx->data.data() + est + 64, 0, 1);
                }
            }
        });
    }

    inline size_t select(uint8_t c, size_t k) const {
        if (__builtin_expect(n == 0, 0)) return 0;
        const size_t num_sb = (n + S_SIZE - 1) / S_SIZE;
        const uint32_t total_c = superblocks[num_sb].count[c];
        if (__builtin_expect(k >= total_c, 0)) return n;

        const size_t sb = search_prefix_interp<uint64_t>(
            0, num_sb - 1, k, 0, total_c,
            [&](size_t i) -> uint64_t { return superblocks[i].count[c]; });

        const size_t start_b = sb * (S_SIZE / B_SIZE);
        const size_t num_b = (n + B_SIZE - 1) / B_SIZE;
        const size_t end_b = std::min((sb + 1) * (S_SIZE / B_SIZE), num_b);
        const uint32_t sb_base = superblocks[sb].count[c];
        const uint32_t sb_total = superblocks[sb + 1].count[c] - sb_base;
        const uint32_t k_rel = static_cast<uint32_t>(k - sb_base);

        const size_t b = (sb_total > 0)
            ? search_prefix_interp<uint32_t>(
                  start_b, end_b - 1, k_rel, 0, sb_total,
                  [&](size_t i) -> uint64_t { return blocks[i].count[c]; })
            : start_b;

        const uint32_t cur_cnt = blocks[b].count[c];
        const uint32_t next_cnt = (b + 1 < end_b)
            ? static_cast<uint32_t>(blocks[b + 1].count[c])
            : sb_total;
        const uint32_t rem = k_rel - cur_cnt;
        const uint32_t blk_cnt = next_cnt - cur_cnt;
        const size_t pos = b * B_SIZE;
        const size_t b_len = std::min(B_SIZE, n - pos);
        const size_t off = (rem * 2 < blk_cnt)
            ? simd::select_bytes(data.data() + pos, b_len, c, rem)
            : simd::select_bytes_backward(data.data() + pos, b_len, c, blk_cnt - 1 - rem);
        return (off < b_len) ? (pos + off) : n;
    }

    // Find the k_occ-th (0-indexed) occurrence of c within [start, end), or n if none.
    inline size_t select_in_range(uint8_t c, size_t start, size_t end, size_t k_occ) const {
        if (__builtin_expect(start >= end || k_occ >= end - start, 0)) return n;
        const size_t range_len = end - start;
        if (range_len <= B_SIZE) {
            const size_t off = simd::select_bytes(data.data() + start, range_len, c, static_cast<uint32_t>(k_occ));
            return (off < range_len) ? (start + off) : n;
        }
        auto [rs, re] = rank_pair(c, start, end);
        if (k_occ >= re - rs) return n;
        return select(c, rs + k_occ);
    }

    inline uint32_t block_count(size_t b_idx, uint8_t c) const {
        return superblocks[(b_idx * B_SIZE) / S_SIZE].count[c] + blocks[b_idx].count[c];
    }

    inline void collect_present_bytes(size_t l, size_t r, uint64_t present[4]) const {
        present[0] = present[1] = present[2] = present[3] = 0;
        if (__builtin_expect(l > r, 0)) return;
        const size_t len = r - l + 1;
        const uint8_t* ptr = data.data();
        alignas(32) uint8_t seen[256] = {};

        if (len < 2 * B_SIZE) {
            size_t i = l;
            for (; i + 4 <= r + 1; i += 4) {
                seen[ptr[i]] = 1;
                seen[ptr[i + 1]] = 1;
                seen[ptr[i + 2]] = 1;
                seen[ptr[i + 3]] = 1;
            }
            for (; i <= r; ++i) seen[ptr[i]] = 1;
            pack_seen_mask(seen, present);
            return;
        }

        const size_t b_start = (l + B_SIZE - 1) / B_SIZE;
        const size_t b_end = (r + 1) / B_SIZE;
        for (size_t i = l; i < b_start * B_SIZE; ++i) seen[ptr[i]] = 1;
        for (size_t i = b_end * B_SIZE; i <= r; ++i) seen[ptr[i]] = 1;
        pack_seen_mask(seen, present);

        if (b_end > b_start) {
            const size_t sb_start = (b_start * B_SIZE) / S_SIZE;
            const size_t sb_end = (b_end * B_SIZE) / S_SIZE;
            const uint16_t* b_s = blocks[b_start].count;
            const uint16_t* b_e = blocks[b_end].count;
            if (sb_start == sb_end) {
                simd::collect_diff_mask16(b_s, b_e, 256, present);
            } else {
                simd::collect_diff_mask32(superblocks[sb_start].count, b_s,
                                          superblocks[sb_end].count, b_e, 256, present);
            }
        }
    }

    inline uint32_t find_first_block_cand(size_t b_start, size_t b_end,
                                          uint32_t cand_start, uint32_t cand_limit) const {
        const size_t sb_s_idx = (b_start * B_SIZE) / S_SIZE;
        const size_t sb_e_idx = (b_end * B_SIZE) / S_SIZE;
        const uint16_t* b_s = blocks[b_start].count;
        const uint16_t* b_e = blocks[b_end].count;

        if (sb_s_idx == sb_e_idx) {
            return simd::find_first_diff16(b_s, b_e, cand_start, cand_limit);
        }
        return simd::find_first_diff32(superblocks[sb_s_idx].count, b_s,
                                       superblocks[sb_e_idx].count, b_e, cand_start, cand_limit);
    }

    template <int MetaLoc, int DataLoc, bool PrefetchData>
    inline void prefetch_rank_impl(uint8_t c, size_t idx) const {
        if (idx == 0 || idx > n) return;
        const size_t b_idx = idx / B_SIZE;
        const size_t offset = idx - b_idx * B_SIZE;
        const bool bwd = (offset > B_SIZE / 2) & ((b_idx + 1) * B_SIZE <= n);
        const size_t tb = b_idx + static_cast<size_t>(bwd);
        const size_t tsb = (tb * B_SIZE) / S_SIZE;
        __builtin_prefetch(&superblocks[tsb].count[c], 0, MetaLoc);
        __builtin_prefetch(&blocks[tb].count[c], 0, MetaLoc);
        if constexpr (PrefetchData) {
            const uint8_t* dp = bwd ? (data.data() + idx) : (data.data() + b_idx * B_SIZE);
            __builtin_prefetch(dp, 0, DataLoc);
            __builtin_prefetch(dp + 64, 0, DataLoc);
        }
    }

    inline void prefetch_block_meta(uint8_t c, size_t idx) const {
        prefetch_rank_impl<1, 0, false>(c, idx);
    }

    inline void prefetch_rank_at(uint8_t c, size_t idx) const {
        prefetch_rank_impl<1, 0, true>(c, idx);
    }

    inline void prefetch_rank_t0(uint8_t c, size_t idx) const {
        prefetch_rank_impl<3, 3, true>(c, idx);
    }

    inline uint32_t count_in_slice(size_t l, size_t r, uint8_t c) const {
        if (__builtin_expect(l > r, 0)) return 0;
        return count_bytes(data.data() + l, r - l + 1, c);
    }

    // Count occurrences of c in [start, end) without computing rank(start) on short ranges.
    inline size_t count_in_range(uint8_t c, size_t start, size_t end) const {
        if (__builtin_expect(start >= end, 0)) return 0;
        if (end > n) end = n;
        if (start >= end) return 0;
        if (end - start <= B_SIZE) {
            return count_bytes(data.data() + start, end - start, c);
        }
        auto [rs, re] = rank_pair(c, start, end);
        return re - rs;
    }

    template <bool PrefetchR, class FirstFn, class SecondFn>
    inline std::pair<size_t, size_t> rank_pair_impl(
        uint8_t c, size_t l, size_t r_plus_1, FirstFn&& first_fn, SecondFn&& second_fn) const {
        if constexpr (PrefetchR) {
            if (__builtin_expect(l >= r_plus_1, 0)) {
                const size_t rl = first_fn(l);
                return {rl, rl};
            }
            const bool same_blk = (l / B_SIZE == (r_plus_1 - 1) / B_SIZE || (r_plus_1 - l) <= 128);
            if (!same_blk) prefetch_rank_at(c, r_plus_1);
            const size_t rl = first_fn(l);
            if (same_blk) return {rl, rl + count_in_slice(l, r_plus_1 - 1, c)};
            return {rl, second_fn(r_plus_1)};
        } else {
            const size_t rl = first_fn(l);
            if (__builtin_expect(l >= r_plus_1, 0)) return {rl, rl};
            if (l / B_SIZE == (r_plus_1 - 1) / B_SIZE || (r_plus_1 - l) <= 128) {
                return {rl, rl + count_in_slice(l, r_plus_1 - 1, c)};
            }
            return {rl, second_fn(r_plus_1)};
        }
    }

    inline std::pair<size_t, size_t> rank_pair(uint8_t c, size_t l, size_t r_plus_1) const {
        auto fn = [&](size_t pos) { return rank(c, pos); };
        return rank_pair_impl<false>(c, l, r_plus_1, fn, fn);
    }

    inline std::pair<size_t, size_t> rank_pair_prefetch_next(
        uint8_t c, size_t l, size_t r_plus_1,
        const PlainByteRank* next_idx, uint8_t next_c, uint64_t cur_C) const {
        auto fn = [&](size_t pos) { return rank_prefetch_next(c, pos, next_idx, next_c, cur_C); };
        return rank_pair_impl<false>(c, l, r_plus_1, fn, fn);
    }

    inline std::pair<size_t, size_t> rank_pair_prefetch_data(
        uint8_t c, size_t l, size_t r_plus_1,
        const PlainByteRank* next_idx, uint64_t cur_C) const {
        return rank_pair_impl<true>(
            c, l, r_plus_1,
            [&](size_t pos) { return rank_prefetch_data(c, pos, next_idx, cur_C); },
            [&](size_t pos) { return rank(c, pos); });
    }

    inline void rank_all_at(size_t idx, uint32_t out_ranks[256]) const {
        if (__builtin_expect(idx == 0, 0)) {
            std::memset(out_ranks, 0, 256 * sizeof(uint32_t));
            return;
        }
        if (__builtin_expect(idx > n, 0)) idx = n;

        const size_t b_idx = idx / B_SIZE;
        const size_t block_start = b_idx * B_SIZE;
        const size_t offset = idx - block_start;
        const uint8_t* ptr = data.data();

        auto add_hist_4x = [&](size_t s, size_t e, bool subtract,
                               const uint32_t* sb_cnt, const uint16_t* b_cnt) {
            alignas(32) uint16_t h[4][256] = {};
            size_t i = s;
            for (; i + 4 <= e; i += 4) {
                h[0][ptr[i]]++;
                h[1][ptr[i + 1]]++;
                h[2][ptr[i + 2]]++;
                h[3][ptr[i + 3]]++;
            }
            for (; i < e; ++i) h[0][ptr[i]]++;
            simd::rank_all_combine_4x(sb_cnt, b_cnt, h, subtract, out_ranks);
        };

        if (offset > B_SIZE / 2 && (b_idx + 1) * B_SIZE <= n) {
            const size_t next_b = b_idx + 1;
            const size_t next_pos = next_b * B_SIZE;
            add_hist_4x(idx, next_pos, true, superblocks[next_pos / S_SIZE].count, blocks[next_b].count);
            return;
        }
        add_hist_4x(block_start, idx, false, superblocks[idx / S_SIZE].count, blocks[b_idx].count);
    }

    inline int range_ranks(size_t l, size_t r, uint8_t syms[256],
                           uint32_t out_rl[256], uint32_t out_rr[256]) const {
        if (__builtin_expect(l > r || n == 0, 0)) return 0;
        if (__builtin_expect(r >= n, 0)) r = n - 1;
        const size_t b_l = l / B_SIZE;
        const size_t b_r = r / B_SIZE;
        if (b_l == b_r) {
            const uint8_t* ptr = data.data();
            const size_t len = r - l + 1;
            if (len <= 16) {
                return range_ranks_small<16>(
                    len,
                    [&](size_t i) { return ptr[l + i]; },
                    [&](uint8_t b) { return rank(b, l); },
                    syms, out_rl, out_rr);
            }
            uint16_t h[256] = {};
            for (size_t i = l; i <= r; ++i) h[ptr[i]]++;
            int k = 0;
            for (int b = 0; b < 256; ++b) {
                if (h[b]) syms[k++] = static_cast<uint8_t>(b);
            }
            if (k < default_multi_threshold) {
                for (int i = 0; i < k; ++i) {
                    const uint32_t rl = static_cast<uint32_t>(rank(syms[i], l));
                    out_rl[i] = rl;
                    out_rr[i] = rl + h[syms[i]];
                }
                return k;
            }
            alignas(32) uint32_t rl_all[256];
            rank_all_at(l, rl_all);
            for (int i = 0; i < k; ++i) {
                const uint8_t b = syms[i];
                out_rl[i] = rl_all[b];
                out_rr[i] = rl_all[b] + h[b];
            }
            return k;
        }
        alignas(32) uint32_t rl_all[256], rr_all[256];
        rank_all_at(l, rl_all);
        rank_all_at(r + 1, rr_all);
        int k = 0;
        for (int b = 0; b < 256; ++b) {
            if (rr_all[b] > rl_all[b]) {
                syms[k] = static_cast<uint8_t>(b);
                out_rl[k] = rl_all[b];
                out_rr[k] = rr_all[b];
                ++k;
            }
        }
        return k;
    }

    inline uint32_t simd_scan_min_ge(size_t l, size_t r, uint8_t min_target) const {
        if (__builtin_expect(l > r, 0)) return 256;
        return simd::raw_min_ge(data.data() + l, r - l + 1, min_target);
    }

    inline bool exists_in_range(size_t l, size_t r, uint8_t target) const {
        if (__builtin_expect(l > r || n == 0, 0)) return false;
        if (r >= n) r = n - 1;
        if (l > r) return false;
        const size_t len = r - l + 1;
        const uint8_t* ptr = data.data();
        if (len < B_SIZE) {
            return simd::exists_byte_slice(ptr + l, len, target);
        }
        const size_t b_start = (l + B_SIZE - 1) / B_SIZE;
        const size_t b_end = (r + 1) / B_SIZE;
        if (b_end > b_start && block_count(b_end, target) > block_count(b_start, target)) {
            return true;
        }
        if (l < b_start * B_SIZE && simd::exists_byte_slice(ptr + l, b_start * B_SIZE - l, target)) {
            return true;
        }
        if (b_end * B_SIZE <= r && simd::exists_byte_slice(ptr + b_end * B_SIZE, r - b_end * B_SIZE + 1, target)) {
            return true;
        }
        return false;
    }

    inline void collect_present_first(size_t l, size_t r, uint64_t present[4]) const {
        if (__builtin_expect(l > r || n == 0, 0)) {
            present[0] = present[1] = present[2] = present[3] = 0;
            return;
        }
        if (r >= n) r = n - 1;
        if (r - l + 1 <= 48) {
            present[0] = present[1] = present[2] = present[3] = 0;
            const uint8_t* ptr = data.data();
            for (size_t i = l; i <= r; ++i) {
                uint8_t b = ptr[i];
                present[b >> 6] |= 1ULL << (b & 63);
            }
            return;
        }
        collect_present_bytes(l, r, present);
    }

    static BYTE_WM_ALWAYS_INLINE uint32_t exists_multi_tails(
        const uint8_t* ptr, size_t l, size_t r, size_t b_start, size_t b_end,
        const uint8_t* miss, int nm) {
        uint32_t mf = 0;
        if (l < b_start * B_SIZE) {
            mf = simd::exists_multi_slice(ptr + l, b_start * B_SIZE - l, miss, nm, mf);
        }
        if (mf != ((1U << nm) - 1U) && b_end * B_SIZE <= r) {
            mf = simd::exists_multi_slice(ptr + b_end * B_SIZE, r - b_end * B_SIZE + 1, miss, nm, mf);
        }
        return mf;
    }

    inline bool intersect_present_bytes(size_t l, size_t r, uint64_t common[4]) const {
        if (__builtin_expect(l > r || n == 0, 0)) {
            common[0] = common[1] = common[2] = common[3] = 0;
            return false;
        }
        if (r >= n) r = n - 1;
        if (l > r) {
            common[0] = common[1] = common[2] = common[3] = 0;
            return false;
        }
        const size_t len = r - l + 1;
        const uint8_t* ptr = data.data();

        // Case 1: Tiny interval -> direct bit-setting
        if (len <= 48) {
            alignas(32) uint64_t p[4] = {0, 0, 0, 0};
            for (size_t i = l; i <= r; ++i) {
                uint8_t b = ptr[i];
                p[b >> 6] |= 1ULL << (b & 63);
            }
            return simd::intersect_mask256(common, p);
        }

        const int pop = __builtin_popcountll(common[0]) + __builtin_popcountll(common[1]) +
                        __builtin_popcountll(common[2]) + __builtin_popcountll(common[3]);

        // Case 2: Sparse candidates (<= 4) -> test only those candidates
        if (pop <= 4) {
            uint8_t cands[4];
            const int nc = simd::extract_mask_bytes(common, cands);
            const size_t b_start = (l + B_SIZE - 1) / B_SIZE;
            const size_t b_end = (r + 1) / B_SIZE;
            uint32_t found = 0;
            if (b_end > b_start) {
                for (int t = 0; t < nc; ++t) {
                    if (block_count(b_end, cands[t]) > block_count(b_start, cands[t])) {
                        found |= (1U << t);
                    }
                }
            }
            const uint32_t all_found = (1U << nc) - 1U;
            if (found != all_found) {
                uint8_t miss[4];
                int miss_orig[4];
                int nm = 0;
                for (int t = 0; t < nc; ++t) {
                    if (!(found & (1U << t))) {
                        miss[nm] = cands[t];
                        miss_orig[nm] = t;
                        ++nm;
                    }
                }
                const uint32_t mf = (b_end > b_start)
                    ? exists_multi_tails(ptr, l, r, b_start, b_end, miss, nm)
                    : simd::exists_multi_slice(ptr + l, len, miss, nm, 0);
                for (int j = 0; j < nm; ++j) {
                    if (mf & (1U << j)) found |= (1U << miss_orig[j]);
                }
            }
            if (found == 0) {
                common[0] = common[1] = common[2] = common[3] = 0;
                return false;
            }
            if (found != all_found) {
                for (int t = 0; t < nc; ++t) {
                    if (!(found & (1U << t))) {
                        common[cands[t] >> 6] &= ~(1ULL << (cands[t] & 63));
                    }
                }
            }
            return true;
        }

        // Case 3: Medium interval (< 2*B_SIZE) -> seen[256] + SIMD pack + intersect
        if (len < 2 * B_SIZE) {
            alignas(32) uint8_t seen[256] = {};
            size_t i = l;
            for (; i + 4 <= r + 1; i += 4) {
                seen[ptr[i]] = 1;
                seen[ptr[i + 1]] = 1;
                seen[ptr[i + 2]] = 1;
                seen[ptr[i + 3]] = 1;
            }
            for (; i <= r; ++i) seen[ptr[i]] = 1;
            alignas(32) uint64_t p[4];
            pack_seen_mask(seen, p);
            return simd::intersect_mask256(common, p);
        }

        // Case 4: Wide interval (>= 2*B_SIZE) -> block-first + word-skipping + tail-skipping
        const size_t b_start = (l + B_SIZE - 1) / B_SIZE;
        const size_t b_end = (r + 1) / B_SIZE;
        alignas(32) uint64_t block_present[4] = {0, 0, 0, 0};

        if (b_end > b_start) {
            const size_t sb_start = (b_start * B_SIZE) / S_SIZE;
            const size_t sb_end = (b_end * B_SIZE) / S_SIZE;
            const uint16_t* b_s = blocks[b_start].count;
            const uint16_t* b_e = blocks[b_end].count;
            if (sb_start == sb_end) {
                simd::collect_diff_mask16(b_s, b_e, 256, block_present, common);
            } else {
                simd::collect_diff_mask32(superblocks[sb_start].count, b_s,
                                          superblocks[sb_end].count, b_e, 256, block_present, common);
            }
        }

        alignas(32) uint64_t miss_arr[4];
        if (simd::compute_missing_mask256(common, block_present, miss_arr)) return true;

        const int n_miss = __builtin_popcountll(miss_arr[0]) + __builtin_popcountll(miss_arr[1]) +
                           __builtin_popcountll(miss_arr[2]) + __builtin_popcountll(miss_arr[3]);
        if (n_miss <= 4) {
            uint8_t miss_syms[4];
            const int nm = simd::extract_mask_bytes(miss_arr, miss_syms);
            const uint32_t mf = exists_multi_tails(ptr, l, r, b_start, b_end, miss_syms, nm);
            for (int j = 0; j < nm; ++j) {
                if (!(mf & (1U << j))) {
                    common[miss_syms[j] >> 6] &= ~(1ULL << (miss_syms[j] & 63));
                }
            }
            return (common[0] | common[1] | common[2] | common[3]) != 0;
        }

        alignas(32) uint8_t seen[256] = {};
        for (size_t i = l; i < b_start * B_SIZE; ++i) seen[ptr[i]] = 1;
        for (size_t i = b_end * B_SIZE; i <= r; ++i) seen[ptr[i]] = 1;
        alignas(32) uint64_t tail_present[4];
        pack_seen_mask(seen, tail_present);
        for (int w = 0; w < 4; ++w) block_present[w] |= tail_present[w];
        return simd::intersect_mask256(common, block_present);
    }

    inline void rank_multi_at(size_t pos, const uint8_t* syms, int m, uint32_t* out) const {
        if (__builtin_expect(pos == 0 || n == 0, 0)) {
            std::memset(out, 0, static_cast<size_t>(m) * sizeof(uint32_t));
            return;
        }
        if (__builtin_expect(pos > n, 0)) pos = n;

        const size_t b_idx = pos / B_SIZE;
        const size_t block_start = b_idx * B_SIZE;
        const size_t offset = pos - block_start;
        const bool backward = (offset > B_SIZE / 2 && (b_idx + 1) * B_SIZE <= n);

        const uint8_t* ptr;
        size_t scan_len;
        const uint32_t* sb_cnt;
        const uint16_t* b_cnt;
        if (backward) {
            const size_t next_b = b_idx + 1;
            const size_t next_pos = next_b * B_SIZE;
            ptr = data.data() + pos;
            scan_len = next_pos - pos;
            sb_cnt = superblocks[next_pos / S_SIZE].count;
            b_cnt = blocks[next_b].count;
        } else {
            ptr = data.data() + block_start;
            scan_len = offset;
            sb_cnt = superblocks[pos / S_SIZE].count;
            b_cnt = blocks[b_idx].count;
        }

        uint32_t cnt[16];
        simd::count_bytes_multi(ptr, scan_len, syms, m, cnt);
        for (int t = 0; t < m; ++t) {
            const uint8_t c = syms[t];
            const uint32_t base = sb_cnt[c] + b_cnt[c];
            out[t] = backward ? (base - cnt[t]) : (base + cnt[t]);
        }
    }

    inline void rank_pair_multi(size_t l, size_t r_plus_1, const uint8_t* syms, int m,
                                uint32_t* out_l, uint32_t* out_r) const {
        rank_multi_at(l, syms, m, out_l);
        if (__builtin_expect(l >= r_plus_1, 0)) {
            std::memcpy(out_r, out_l, static_cast<size_t>(m) * sizeof(uint32_t));
            return;
        }
        if (r_plus_1 > n) r_plus_1 = n;
        const size_t span = r_plus_1 - l;
        const size_t offset_r = r_plus_1 % B_SIZE;
        const size_t dist_r = std::min(offset_r, B_SIZE - offset_r);

        if (span <= 1024 && (l / B_SIZE == (r_plus_1 - 1) / B_SIZE || span <= dist_r)) {
            uint32_t cnt[16];
            simd::count_bytes_multi(data.data() + l, span, syms, m, cnt);
            for (int t = 0; t < m; ++t) out_r[t] = out_l[t] + cnt[t];
            return;
        }
        rank_multi_at(r_plus_1, syms, m, out_r);
    }

    inline void rank_pair_all(size_t l, size_t r_plus_1, uint32_t out_l[256], uint32_t out_r[256]) const {
        rank_all_at(l, out_l);
        if (__builtin_expect(l >= r_plus_1, 0)) {
            std::memcpy(out_r, out_l, 256 * sizeof(uint32_t));
            return;
        }
        if (r_plus_1 > n) r_plus_1 = n;
        const size_t span = r_plus_1 - l;
        const size_t offset_r = r_plus_1 % B_SIZE;
        const size_t dist_r = std::min(offset_r, B_SIZE - offset_r);
        if (span <= dist_r && span <= 512) {
            std::memcpy(out_r, out_l, 256 * sizeof(uint32_t));
            const uint8_t* ptr = data.data();
            for (size_t i = l; i < r_plus_1; ++i) out_r[ptr[i]]++;
            return;
        }
        rank_all_at(r_plus_1, out_r);
    }

    inline void prefetch_data_at(size_t pos) const {
        if (pos < n) __builtin_prefetch(data.data() + pos, 0, 1);
    }

    inline void prefetch_payload_at(size_t pos, bool is_range) const {
        if (pos < n) {
            __builtin_prefetch(data.data() + pos, 0, 1);
            if (is_range) __builtin_prefetch(&blocks[pos / B_SIZE], 0, 1);
        }
    }

    inline void prefetch_rank_endpoints(size_t l, size_t r_plus_1) const {
        auto pf = [&](size_t pos) {
            if (pos == 0 || pos > n) return;
            const size_t b_idx = pos / B_SIZE;
            const size_t offset = pos - b_idx * B_SIZE;
            const bool backward = (offset > B_SIZE / 2 && (b_idx + 1) * B_SIZE <= n);
            const uint8_t* dp = backward ? (data.data() + pos) : (data.data() + b_idx * B_SIZE);
            __builtin_prefetch(dp, 0, 1);
            __builtin_prefetch(dp + 64, 0, 1);
            __builtin_prefetch(&blocks[backward ? b_idx + 1 : b_idx], 0, 1);
        };
        pf(l);
        pf(r_plus_1);
    }

    inline size_t select_in_block(size_t b, uint8_t c, uint32_t rem) const {
        size_t pos = b * B_SIZE;
        size_t limit = std::min(pos + B_SIZE, n);
        size_t off = simd::select_bytes(data.data() + pos, limit - pos, c, rem);
        return (pos + off < limit) ? (pos + off) : n;
    }

    template <bool UseInterp>
    inline size_t select_from_impl(uint8_t c, size_t k, size_t min_pos) const {
        if (n == 0 || min_pos >= n) return n;
        const size_t num_sb = (n + S_SIZE - 1) / S_SIZE;
        if (k >= superblocks[num_sb].count[c]) return n;
        const size_t start_sb = min_pos / S_SIZE;
        const size_t max_sb = num_sb - 1;

        auto sb_cnt = [&](size_t i) -> uint64_t { return superblocks[i].count[c]; };
        const size_t sb = UseInterp
            ? search_prefix_interp<uint64_t>(start_sb, max_sb, k, superblocks[start_sb].count[c],
                                             superblocks[num_sb].count[c], sb_cnt)
            : search_prefix_exp_bin(start_sb, max_sb, k, sb_cnt);

        const size_t sb_first_b = sb * (S_SIZE / B_SIZE);
        const size_t num_b = (n + B_SIZE - 1) / B_SIZE;
        const size_t end_b = std::min((sb + 1) * (S_SIZE / B_SIZE), num_b) - 1;
        const size_t start_b = std::min(std::max(sb_first_b, min_pos / B_SIZE), end_b);

        const uint32_t sb_base = superblocks[sb].count[c];
        auto blk_cnt = [&](size_t i) -> uint64_t { return sb_base + blocks[i].count[c]; };
        const size_t b = UseInterp
            ? search_prefix_interp<uint64_t>(start_b, end_b, k, sb_base + blocks[start_b].count[c],
                                             superblocks[sb + 1].count[c], blk_cnt)
            : search_prefix_exp_bin(start_b, end_b, k, blk_cnt);

        const uint32_t cur = sb_base + blocks[b].count[c];
        return select_in_block(b, c, static_cast<uint32_t>(k - cur));
    }

    // Select with lower-bound hint min_pos (uses exponential search from min_pos)
    inline size_t select_from(uint8_t c, size_t k, size_t min_pos) const {
        return select_from_impl<false>(c, k, min_pos);
    }

    // Select with lower-bound hint min_pos + interpolation-seeded bidirectional exponential search
    inline size_t select_interp(uint8_t c, size_t k, size_t min_pos) const {
        return select_from_impl<true>(c, k, min_pos);
    }

    size_t serialize(std::ostream& out) const {
        size_t written = write_pod(n, out);
        written += write_pod_vec(data, out);
        written += write_pod_vec(superblocks, out);
        written += write_pod_vec(blocks, out);
        return written;
    }

    void load(std::istream& in) {
        read_pod(n, in);
        read_pod_vec(data, in);
        read_pod_vec(superblocks, in);
        read_pod_vec(blocks, in);
    }

    size_t space_bytes() const {
        return data.size() + superblocks.size() * sizeof(Superblock) + blocks.size() * sizeof(Block);
    }
};

} // namespace byte_wm::detail

#undef BYTE_WM_ALWAYS_INLINE
#include <byte_wm/simd/target_pop.hpp>

#endif // BYTE_WM_PLAIN_BYTE_RANK_HPP
