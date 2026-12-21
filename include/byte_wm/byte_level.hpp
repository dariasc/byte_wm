/*
 * byte_level.hpp
 *
 * Plain Byte Rank Index with 2-level sampling (Superblock/Block)
 * and AVX2 SIMD scanning.
 */

#ifndef BYTE_WM_BYTE_LEVEL_HPP
#define BYTE_WM_BYTE_LEVEL_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <new>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#include <byte_wm/simd/simd_kernels.hpp>

namespace byte_wm::detail {

template <class T>
struct HugePageAllocator {
    using value_type = T;
    static constexpr size_t HUGE_PAGE_SIZE = 2ULL << 20;

    HugePageAllocator() noexcept = default;
    template <class U>
    HugePageAllocator(const HugePageAllocator<U>&) noexcept {}

    T* allocate(size_t count) {
        if (count == 0) return nullptr;
        if (count > static_cast<size_t>(-1) / sizeof(T)) throw std::bad_alloc();
        const size_t bytes = count * sizeof(T);
#if defined(__linux__) && defined(MADV_HUGEPAGE) && !defined(BYTE_WM_DISABLE_HUGEPAGE)
        if (bytes >= HUGE_PAGE_SIZE) {
            void* p = nullptr;
            if (posix_memalign(&p, HUGE_PAGE_SIZE, bytes) != 0 || !p) {
                throw std::bad_alloc();
            }
            madvise(p, bytes, MADV_HUGEPAGE);
            return static_cast<T*>(p);
        }
#endif
        return static_cast<T*>(::operator new(bytes, std::align_val_t{alignof(T)}));
    }

    void deallocate(T* p, size_t count) noexcept {
        if (!p) return;
#if defined(__linux__) && defined(MADV_HUGEPAGE) && !defined(BYTE_WM_DISABLE_HUGEPAGE)
        if (count * sizeof(T) >= HUGE_PAGE_SIZE) {
            std::free(p);
            return;
        }
#else
        (void)count;
#endif
        ::operator delete(p, std::align_val_t{alignof(T)});
    }
};

template <class T, class U>
inline bool operator==(const HugePageAllocator<T>&, const HugePageAllocator<U>&) noexcept { return true; }
template <class T, class U>
inline bool operator!=(const HugePageAllocator<T>&, const HugePageAllocator<U>&) noexcept { return false; }

} // namespace byte_wm::detail

#if defined(__GNUC__) || defined(__clang__)
#define BYTE_WM_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define BYTE_WM_ALWAYS_INLINE inline
#endif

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

    inline uint32_t rank(uint8_t c, size_t idx) const {
        if (__builtin_expect(idx == 0, 0)) return 0;
        if (__builtin_expect(idx > n, 0)) idx = n;

        size_t b_idx = idx / B_SIZE;
        size_t block_start = b_idx * B_SIZE;
        size_t offset = idx - block_start;

        if (offset > B_SIZE / 2 && (b_idx + 1) * B_SIZE <= n) {
            const uint8_t* ptr = data.data() + idx;
            __builtin_prefetch(ptr, 0, 1);
            __builtin_prefetch(ptr + 64, 0, 1);
            size_t next_b = b_idx + 1;
            size_t next_pos = next_b * B_SIZE;
            uint32_t total = superblocks[next_pos / S_SIZE].count[c] + blocks[next_b].count[c];
            return total - count_bytes(ptr, next_pos - idx, c);
        }

        const uint8_t* ptr = data.data() + block_start;
        __builtin_prefetch(ptr, 0, 1);
        __builtin_prefetch(ptr + 64, 0, 1);
        uint32_t total = superblocks[idx / S_SIZE].count[c] + blocks[b_idx].count[c];
        return total + count_bytes(ptr, offset, c);
    }

    inline uint32_t rank_prefetch_next(
        uint8_t c, size_t idx,
        const PlainByteRank* next_idx, uint8_t next_c, uint64_t cur_C) const {
        if (__builtin_expect(idx == 0, 0)) return 0;
        if (__builtin_expect(idx > n, 0)) idx = n;

        const size_t b_idx = idx / B_SIZE;
        const size_t block_start = b_idx * B_SIZE;
        const size_t offset = idx - block_start;

        auto prefetch_next = [&](uint32_t total) {
            if (next_idx) {
                const uint64_t est = cur_C + total;
                if (est <= next_idx->n) {
                    next_idx->prefetch_rank_at(next_c, static_cast<size_t>(est));
                }
            }
        };

        if (offset > B_SIZE / 2 && (b_idx + 1) * B_SIZE <= n) {
            const uint8_t* ptr = data.data() + idx;
            const size_t next_b = b_idx + 1;
            const size_t next_pos = next_b * B_SIZE;
            const uint32_t total = superblocks[next_pos / S_SIZE].count[c] + blocks[next_b].count[c];
            prefetch_next(total);
            return total - count_bytes(ptr, next_pos - idx, c);
        }

        const uint8_t* ptr = data.data() + block_start;
        const uint32_t total = superblocks[idx / S_SIZE].count[c] + blocks[b_idx].count[c];
        prefetch_next(total);
        return total + count_bytes(ptr, offset, c);
    }

    inline uint32_t rank_prefetch_data(
        uint8_t c, size_t idx, const PlainByteRank* next_idx, uint64_t cur_C) const {
        if (__builtin_expect(idx == 0, 0)) return 0;
        if (__builtin_expect(idx > n, 0)) idx = n;

        const size_t b_idx = idx / B_SIZE;
        const size_t block_start = b_idx * B_SIZE;
        const size_t offset = idx - block_start;

        auto prefetch_data = [&](uint32_t total) {
            if (next_idx) {
                const uint64_t est = cur_C + total;
                if (est <= next_idx->n) {
                    __builtin_prefetch(next_idx->data.data() + est, 0, 1);
                    __builtin_prefetch(next_idx->data.data() + est + 64, 0, 1);
                }
            }
        };

        if (offset > B_SIZE / 2 && (b_idx + 1) * B_SIZE <= n) {
            const uint8_t* ptr = data.data() + idx;
            const size_t next_b = b_idx + 1;
            const size_t next_pos = next_b * B_SIZE;
            const uint32_t total = superblocks[next_pos / S_SIZE].count[c] + blocks[next_b].count[c];
            prefetch_data(total);
            return total - count_bytes(ptr, next_pos - idx, c);
        }

        const uint8_t* ptr = data.data() + block_start;
        const uint32_t total = superblocks[idx / S_SIZE].count[c] + blocks[b_idx].count[c];
        prefetch_data(total);
        return total + count_bytes(ptr, offset, c);
    }

    inline size_t select(uint8_t c, size_t k) const {
        if (__builtin_expect(n == 0, 0)) return 0;
        const size_t num_sb = (n + S_SIZE - 1) / S_SIZE;
        const uint32_t total_c = superblocks[num_sb].count[c];
        if (__builtin_expect(k >= total_c, 0)) return n;

        // Interpolation + exponential bracket + binary search over superblocks
        size_t sb = 0;
        if (num_sb > 1) {
            size_t est = static_cast<size_t>((static_cast<uint64_t>(k) * num_sb) / total_c);
            if (est >= num_sb) est = num_sb - 1;
            size_t low_sb, high_sb;
            if (superblocks[est].count[c] <= k) {
                low_sb = est;
                size_t step = 1;
                while (low_sb + step < num_sb && superblocks[low_sb + step].count[c] <= k) {
                    low_sb += step;
                    step <<= 1;
                }
                high_sb = std::min(num_sb - 1, low_sb + step - 1);
                sb = low_sb;
                ++low_sb;
            } else {
                high_sb = est;
                size_t step = 1;
                while (high_sb > step && superblocks[high_sb - step].count[c] > k) {
                    high_sb -= step;
                    step <<= 1;
                }
                low_sb = (high_sb > step) ? (high_sb - step) : 0;
                --high_sb;
                sb = low_sb;
            }
            while (low_sb <= high_sb) {
                size_t mid = low_sb + (high_sb - low_sb) / 2;
                if (superblocks[mid].count[c] <= k) {
                    sb = mid;
                    low_sb = mid + 1;
                } else {
                    if (mid == 0) break;
                    high_sb = mid - 1;
                }
            }
        }

        const size_t start_b = sb * (S_SIZE / B_SIZE);
        const size_t num_b = (n + B_SIZE - 1) / B_SIZE;
        const size_t end_b = std::min((sb + 1) * (S_SIZE / B_SIZE), num_b);
        const uint32_t sb_base = superblocks[sb].count[c];
        const uint32_t sb_total = superblocks[sb + 1].count[c] - sb_base;
        const uint32_t k_rel = static_cast<uint32_t>(k - sb_base);

        // Interpolation + exponential bracket + binary search over blocks within superblock
        size_t b = start_b;
        const size_t num_blk = end_b - start_b;
        if (num_blk > 1 && sb_total > 0) {
            size_t est = start_b + static_cast<size_t>((k_rel * static_cast<uint32_t>(num_blk)) / sb_total);
            if (est >= end_b) est = end_b - 1;
            size_t low_b, high_b;
            if (blocks[est].count[c] <= k_rel) {
                low_b = est;
                size_t step = 1;
                while (low_b + step < end_b && blocks[low_b + step].count[c] <= k_rel) {
                    low_b += step;
                    step <<= 1;
                }
                high_b = std::min(end_b - 1, low_b + step - 1);
                b = low_b;
                ++low_b;
            } else {
                high_b = est;
                size_t step = 1;
                while (high_b > start_b + step && blocks[high_b - step].count[c] > k_rel) {
                    high_b -= step;
                    step <<= 1;
                }
                low_b = (high_b > start_b + step) ? (high_b - step) : start_b;
                --high_b;
                b = low_b;
            }
            while (low_b <= high_b) {
                size_t mid = low_b + (high_b - low_b) / 2;
                if (blocks[mid].count[c] <= k_rel) {
                    b = mid;
                    low_b = mid + 1;
                } else {
                    if (mid == start_b) break;
                    high_b = mid - 1;
                }
            }
        }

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

    inline void prefetch_block_meta(uint8_t c, size_t idx) const {
        if (idx == 0 || idx > n) return;
        const size_t b_idx = idx / B_SIZE;
        const size_t offset = idx - b_idx * B_SIZE;
        const bool bwd = (offset > B_SIZE / 2) & ((b_idx + 1) * B_SIZE <= n);
        const size_t tb = b_idx + static_cast<size_t>(bwd);
        const size_t tsb = (tb * B_SIZE) / S_SIZE;
        __builtin_prefetch(&superblocks[tsb].count[c], 0, 1);
        __builtin_prefetch(&blocks[tb].count[c], 0, 1);
    }

    inline void prefetch_rank_at(uint8_t c, size_t idx) const {
        if (idx == 0 || idx > n) return;
        const size_t b_idx = idx / B_SIZE;
        const size_t offset = idx - b_idx * B_SIZE;
        const bool bwd = (offset > B_SIZE / 2) & ((b_idx + 1) * B_SIZE <= n);
        const size_t tb = b_idx + static_cast<size_t>(bwd);
        const size_t tsb = (tb * B_SIZE) / S_SIZE;
        const uint8_t* dp = bwd ? (data.data() + idx) : (data.data() + b_idx * B_SIZE);
        __builtin_prefetch(&superblocks[tsb].count[c], 0, 1);
        __builtin_prefetch(&blocks[tb].count[c], 0, 1);
        __builtin_prefetch(dp, 0, 0);
        __builtin_prefetch(dp + 64, 0, 0);
    }

    inline void prefetch_rank_t0(uint8_t c, size_t idx) const {
        if (idx == 0 || idx > n) return;
        const size_t b_idx = idx / B_SIZE;
        const size_t offset = idx - b_idx * B_SIZE;
        const bool bwd = (offset > B_SIZE / 2) & ((b_idx + 1) * B_SIZE <= n);
        const size_t tb = b_idx + static_cast<size_t>(bwd);
        const size_t tsb = (tb * B_SIZE) / S_SIZE;
        const uint8_t* dp = bwd ? (data.data() + idx) : (data.data() + b_idx * B_SIZE);
        __builtin_prefetch(&superblocks[tsb].count[c], 0, 3);
        __builtin_prefetch(&blocks[tb].count[c], 0, 3);
        __builtin_prefetch(dp, 0, 3);
        __builtin_prefetch(dp + 64, 0, 3);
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

    inline std::pair<size_t, size_t> rank_pair(uint8_t c, size_t l, size_t r_plus_1) const {
        const size_t rl = rank(c, l);
        if (__builtin_expect(l >= r_plus_1, 0)) return {rl, rl};
        if (l / B_SIZE == (r_plus_1 - 1) / B_SIZE || (r_plus_1 - l) <= 128) {
            return {rl, rl + count_in_slice(l, r_plus_1 - 1, c)};
        }
        return {rl, rank(c, r_plus_1)};
    }

    inline std::pair<size_t, size_t> rank_pair_prefetch_next(
        uint8_t c, size_t l, size_t r_plus_1,
        const PlainByteRank* next_idx, uint8_t next_c, uint64_t cur_C) const {
        const size_t rl = rank_prefetch_next(c, l, next_idx, next_c, cur_C);
        if (__builtin_expect(l >= r_plus_1, 0)) return {rl, rl};
        if (l / B_SIZE == (r_plus_1 - 1) / B_SIZE || (r_plus_1 - l) <= 128) {
            return {rl, rl + count_in_slice(l, r_plus_1 - 1, c)};
        }
        return {rl, rank_prefetch_next(c, r_plus_1, next_idx, next_c, cur_C)};
    }

    inline std::pair<size_t, size_t> rank_pair_prefetch_data(
        uint8_t c, size_t l, size_t r_plus_1,
        const PlainByteRank* next_idx, uint64_t cur_C) const {
        if (__builtin_expect(l >= r_plus_1, 0)) {
            size_t rl = rank_prefetch_data(c, l, next_idx, cur_C);
            return {rl, rl};
        }
        const bool same_blk = (l / B_SIZE == (r_plus_1 - 1) / B_SIZE || (r_plus_1 - l) <= 128);
        if (!same_blk) {
            prefetch_rank_at(c, r_plus_1);
        }
        const size_t rl = rank_prefetch_data(c, l, next_idx, cur_C);
        if (same_blk) {
            return {rl, rl + count_in_slice(l, r_plus_1 - 1, c)};
        }
        return {rl, rank(c, r_plus_1)};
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
                uint8_t tmp[16];
                for (size_t i = 0; i < len; ++i) {
                    const uint8_t v = ptr[l + i];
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
                    const uint32_t rl = static_cast<uint32_t>(rank(b, l));
                    syms[k] = b;
                    out_rl[k] = rl;
                    out_rr[k] = rl + static_cast<uint32_t>(j - i);
                    ++k;
                    i = j;
                }
                return k;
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
            int nc = 0;
            for (int w = 0; w < 4; ++w) {
                uint64_t m = common[w];
                while (m) {
                    int bit = __builtin_ctzll(m);
                    cands[nc++] = static_cast<uint8_t>(w * 64 + bit);
                    m &= m - 1;
                }
            }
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
                uint32_t mf = 0;
                if (b_end > b_start) {
                    if (l < b_start * B_SIZE) {
                        mf = simd::exists_multi_slice(ptr + l, b_start * B_SIZE - l, miss, nm, mf);
                    }
                    if (mf != ((1U << nm) - 1U) && b_end * B_SIZE <= r) {
                        mf = simd::exists_multi_slice(ptr + b_end * B_SIZE, r - b_end * B_SIZE + 1, miss, nm, mf);
                    }
                } else {
                    mf = simd::exists_multi_slice(ptr + l, len, miss, nm, 0);
                }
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
            int nm = 0;
            for (int w = 0; w < 4; ++w) {
                uint64_t m = miss_arr[w];
                while (m) {
                    int bit = __builtin_ctzll(m);
                    miss_syms[nm++] = static_cast<uint8_t>(w * 64 + bit);
                    m &= m - 1;
                }
            }
            uint32_t mf = 0;
            if (l < b_start * B_SIZE) {
                mf = simd::exists_multi_slice(ptr + l, b_start * B_SIZE - l, miss_syms, nm, mf);
            }
            if (mf != ((1U << nm) - 1U) && b_end * B_SIZE <= r) {
                mf = simd::exists_multi_slice(ptr + b_end * B_SIZE, r - b_end * B_SIZE + 1, miss_syms, nm, mf);
            }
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

        int t = 0;
        for (; t + 4 <= m; t += 4) {
            uint32_t cnt[4];
            simd::count_bytes_multi4(ptr, scan_len, syms + t, cnt);
            for (int j = 0; j < 4; ++j) {
                uint8_t c = syms[t + j];
                uint32_t base = sb_cnt[c] + b_cnt[c];
                out[t + j] = backward ? (base - cnt[j]) : (base + cnt[j]);
            }
        }
        if (t + 2 <= m) {
            uint32_t c0, c1;
            simd::count_bytes_multi2(ptr, scan_len, syms[t], syms[t + 1], c0, c1);
            uint32_t base0 = sb_cnt[syms[t]] + b_cnt[syms[t]];
            uint32_t base1 = sb_cnt[syms[t + 1]] + b_cnt[syms[t + 1]];
            out[t] = backward ? (base0 - c0) : (base0 + c0);
            out[t + 1] = backward ? (base1 - c1) : (base1 + c1);
            t += 2;
        }
        if (t < m) {
            uint8_t c = syms[t];
            uint32_t base = sb_cnt[c] + b_cnt[c];
            uint32_t cnt = (scan_len > 0) ? count_bytes(ptr, scan_len, c) : 0;
            out[t] = backward ? (base - cnt) : (base + cnt);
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
            const uint8_t* ptr = data.data() + l;
            int t = 0;
            for (; t + 4 <= m; t += 4) {
                uint32_t cnt[4];
                simd::count_bytes_multi4(ptr, span, syms + t, cnt);
                for (int j = 0; j < 4; ++j) out_r[t + j] = out_l[t + j] + cnt[j];
            }
            if (t + 2 <= m) {
                uint32_t c0, c1;
                simd::count_bytes_multi2(ptr, span, syms[t], syms[t + 1], c0, c1);
                out_r[t] = out_l[t] + c0;
                out_r[t + 1] = out_l[t + 1] + c1;
                t += 2;
            }
            if (t < m) {
                out_r[t] = out_l[t] + count_bytes(ptr, span, syms[t]);
            }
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

    // Select with lower-bound hint min_pos (uses exponential search from min_pos)
    inline size_t select_from(uint8_t c, size_t k, size_t min_pos) const {
        if (n == 0 || min_pos >= n) return n;
        size_t num_sb = (n + S_SIZE - 1) / S_SIZE;
        if (k >= superblocks[num_sb].count[c]) return n;
        size_t start_sb = min_pos / S_SIZE;
        size_t max_sb = num_sb - 1;

        size_t low_sb = start_sb;
        size_t step = 1;
        size_t high_sb = std::min(start_sb + step, max_sb);
        while (high_sb < max_sb && superblocks[high_sb].count[c] <= k) {
            low_sb = high_sb;
            step <<= 1;
            high_sb = std::min(start_sb + step, max_sb);
        }
        size_t sb = low_sb;
        while (low_sb <= high_sb) {
            size_t mid = low_sb + (high_sb - low_sb) / 2;
            if (superblocks[mid].count[c] <= k) {
                sb = mid;
                low_sb = mid + 1;
            } else {
                if (mid == 0) break;
                high_sb = mid - 1;
            }
        }

        size_t sb_first_b = sb * (S_SIZE / B_SIZE);
        size_t num_b = (n + B_SIZE - 1) / B_SIZE;
        size_t end_b = std::min((sb + 1) * (S_SIZE / B_SIZE), num_b) - 1;
        size_t start_b = std::max(sb_first_b, min_pos / B_SIZE);
        if (start_b > end_b) start_b = end_b;

        size_t low_b = start_b;
        step = 1;
        size_t high_b = std::min(start_b + step, end_b);
        while (high_b < end_b && (superblocks[sb].count[c] + blocks[high_b].count[c]) <= k) {
            low_b = high_b;
            step <<= 1;
            high_b = std::min(start_b + step, end_b);
        }
        size_t b = low_b;
        while (low_b <= high_b) {
            size_t mid = low_b + (high_b - low_b) / 2;
            uint32_t count_mid = superblocks[sb].count[c] + blocks[mid].count[c];
            if (count_mid <= k) {
                b = mid;
                low_b = mid + 1;
            } else {
                if (mid == 0) break;
                high_b = mid - 1;
            }
        }

        uint32_t cur = superblocks[sb].count[c] + blocks[b].count[c];
        return select_in_block(b, c, static_cast<uint32_t>(k - cur));
    }

    // Select with lower-bound hint min_pos + interpolation-seeded bidirectional exponential search
    inline size_t select_interp(uint8_t c, size_t k, size_t min_pos) const {
        if (n == 0 || min_pos >= n) return n;
        size_t num_sb = (n + S_SIZE - 1) / S_SIZE;
        if (k >= superblocks[num_sb].count[c]) return n;
        size_t start_sb = min_pos / S_SIZE;
        size_t max_sb = num_sb - 1;

        uint32_t c_low = superblocks[start_sb].count[c];
        uint32_t c_high = superblocks[num_sb].count[c];
        size_t est_sb = start_sb;
        if (c_high > c_low && k > c_low) {
            uint64_t num = static_cast<uint64_t>(k - c_low) * static_cast<uint64_t>(num_sb - start_sb);
            est_sb = start_sb + static_cast<size_t>(num / static_cast<uint64_t>(c_high - c_low));
            if (est_sb > max_sb) est_sb = max_sb;
        }

        size_t low_sb = start_sb;
        size_t high_sb = max_sb;
        if (superblocks[est_sb].count[c] <= k) {
            low_sb = est_sb;
            size_t step = 1;
            high_sb = std::min(est_sb + step, max_sb);
            while (high_sb < max_sb && superblocks[high_sb].count[c] <= k) {
                low_sb = high_sb;
                step <<= 1;
                high_sb = std::min(est_sb + step, max_sb);
            }
        } else {
            high_sb = est_sb;
            size_t step = 1;
            low_sb = (est_sb > start_sb + step) ? (est_sb - step) : start_sb;
            while (low_sb > start_sb && superblocks[low_sb].count[c] > k) {
                high_sb = low_sb;
                step <<= 1;
                low_sb = (est_sb > start_sb + step) ? (est_sb - step) : start_sb;
            }
        }

        size_t sb = low_sb;
        while (low_sb <= high_sb) {
            size_t mid = low_sb + (high_sb - low_sb) / 2;
            if (superblocks[mid].count[c] <= k) {
                sb = mid;
                low_sb = mid + 1;
            } else {
                if (mid == 0) break;
                high_sb = mid - 1;
            }
        }

        size_t sb_first_b = sb * (S_SIZE / B_SIZE);
        size_t num_b = (n + B_SIZE - 1) / B_SIZE;
        size_t end_b = std::min((sb + 1) * (S_SIZE / B_SIZE), num_b) - 1;
        size_t start_b = std::max(sb_first_b, min_pos / B_SIZE);
        if (start_b > end_b) start_b = end_b;

        uint32_t sb_base = superblocks[sb].count[c];
        uint32_t b_low_cnt = sb_base + blocks[start_b].count[c];
        uint32_t b_high_cnt = superblocks[sb + 1].count[c];
        size_t est_b = start_b;
        if (b_high_cnt > b_low_cnt && k > b_low_cnt && end_b > start_b) {
            uint64_t num = static_cast<uint64_t>(k - b_low_cnt) * static_cast<uint64_t>(end_b - start_b + 1);
            est_b = start_b + static_cast<size_t>(num / static_cast<uint64_t>(b_high_cnt - b_low_cnt));
            if (est_b > end_b) est_b = end_b;
        }

        size_t low_b = start_b;
        size_t high_b = end_b;
        if ((sb_base + blocks[est_b].count[c]) <= k) {
            low_b = est_b;
            size_t step = 1;
            high_b = std::min(est_b + step, end_b);
            while (high_b < end_b && (sb_base + blocks[high_b].count[c]) <= k) {
                low_b = high_b;
                step <<= 1;
                high_b = std::min(est_b + step, end_b);
            }
        } else {
            high_b = est_b;
            size_t step = 1;
            low_b = (est_b > start_b + step) ? (est_b - step) : start_b;
            while (low_b > start_b && (sb_base + blocks[low_b].count[c]) > k) {
                high_b = low_b;
                step <<= 1;
                low_b = (est_b > start_b + step) ? (est_b - step) : start_b;
            }
        }

        size_t b = low_b;
        while (low_b <= high_b) {
            size_t mid = low_b + (high_b - low_b) / 2;
            uint32_t count_mid = sb_base + blocks[mid].count[c];
            if (count_mid <= k) {
                b = mid;
                low_b = mid + 1;
            } else {
                if (mid == 0) break;
                high_b = mid - 1;
            }
        }

        uint32_t cur = sb_base + blocks[b].count[c];
        return select_in_block(b, c, static_cast<uint32_t>(k - cur));
    }

    size_t space_bytes() const {
        return data.size() + superblocks.size() * sizeof(Superblock) + blocks.size() * sizeof(Block);
    }

    static BYTE_WM_ALWAYS_INLINE void scan_avx2_8buckets(const uint8_t* ptr, size_t len, size_t shift,
                                                     size_t num_buckets, uint64_t* res) {
        simd::scan_8buckets(ptr, len, shift, num_buckets, res);
    }

    inline void count_buckets_in_slice(size_t left, size_t right, size_t shift,
                                       size_t num_buckets, uint64_t* res) const {
        if (__builtin_expect(left > right || n == 0, 0)) return;
        const uint8_t* ptr = data.data();
        const uint64_t len = right - left + 1;
        if (len < 2 * B_SIZE) {
            scan_avx2_8buckets(ptr + left, len, shift, num_buckets, res);
            return;
        }

        const size_t b_start = (left + B_SIZE - 1) / B_SIZE;
        const size_t b_end = (right + 1) / B_SIZE;
        scan_avx2_8buckets(ptr + left, b_start * B_SIZE - left, shift, num_buckets, res);
        scan_avx2_8buckets(ptr + b_end * B_SIZE, right + 1 - b_end * B_SIZE, shift, num_buckets, res);

        if (b_end > b_start) {
            const size_t sb_start = (b_start * B_SIZE) / S_SIZE;
            const size_t sb_end = (b_end * B_SIZE) / S_SIZE;
            const size_t limit = std::min<size_t>(8, num_buckets);
            simd::add_bucket_counts(superblocks[sb_start].count, blocks[b_start].count,
                                    superblocks[sb_end].count, blocks[b_end].count,
                                    shift, limit, res);
        }
    }

    inline void count_histogram_in_slice(size_t left, size_t right, uint32_t counts[256]) const {
        if (__builtin_expect(left > right || n == 0, 0)) return;
        const uint64_t len = right - left + 1;
        const uint8_t* ptr = data.data();
        if (len < 2 * B_SIZE) {
            for (uint64_t i = left; i <= right; ++i) counts[ptr[i]]++;
            return;
        }
        const size_t b_start = (left + B_SIZE - 1) / B_SIZE;
        const size_t b_end = (right + 1) / B_SIZE;
        for (size_t i = left; i < b_start * B_SIZE; ++i) counts[ptr[i]]++;
        for (size_t i = b_end * B_SIZE; i <= right; ++i) counts[ptr[i]]++;
        if (b_end > b_start) {
            const size_t sb_start = (b_start * B_SIZE) / S_SIZE;
            const size_t sb_end = (b_end * B_SIZE) / S_SIZE;
            simd::add_histogram_diff(superblocks[sb_start].count, blocks[b_start].count,
                                     superblocks[sb_end].count, blocks[b_end].count, counts);
        }
    }
};

// =============================================================================
// CompressedByteRank: Structured Adaptive Blocks + Tight-Alphabet Metadata
// =============================================================================
template <size_t B_SIZE = 2048, size_t S_SIZE = 65536>
class CompressedByteRank {
    static_assert(B_SIZE >= 64 && B_SIZE % 64 == 0 && S_SIZE % B_SIZE == 0 && S_SIZE <= 65536,
                  "Invalid B_SIZE / S_SIZE configuration for CompressedByteRank");

    static constexpr size_t W64 = B_SIZE / 64;
    static constexpr size_t PLANE_BYTES = B_SIZE / 8;

    enum Mode : uint8_t {
        MODE_CONST = 0,
        MODE_TOP1 = 1,
        MODE_TOP3 = 2,
        MODE_TOP7 = 3,
        MODE_SOARLE = 4,
        MODE_RAW = 5
    };

private:
    static BYTE_WM_ALWAYS_INLINE uint16_t load_u16(const uint8_t* p) {
        uint16_t v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    static BYTE_WM_ALWAYS_INLINE void store_u16(uint8_t* p, uint16_t v) {
        std::memcpy(p, &v, sizeof(v));
    }

    static BYTE_WM_ALWAYS_INLINE uint16_t soarle_find_run(const uint8_t* ends, uint16_t R, uint16_t off) {
        if (R <= 64) {
            return simd::soarle_find_run_small(ends, R, off);
        }
        uint16_t lo = 0, hi = static_cast<uint16_t>(R - 1);
        while (lo < hi) {
            uint16_t mid = static_cast<uint16_t>((lo + hi) >> 1);
            if (load_u16(ends + static_cast<size_t>(mid) * 2) <= off) {
                lo = static_cast<uint16_t>(mid + 1);
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    static BYTE_WM_ALWAYS_INLINE uint64_t load_u64(const uint8_t* p) {
        uint64_t v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    static BYTE_WM_ALWAYS_INLINE void store_u64(uint8_t* p, uint64_t v) {
        std::memcpy(p, &v, sizeof(v));
    }

    static BYTE_WM_ALWAYS_INLINE uint32_t count_bytes(const uint8_t* ptr, size_t len, uint8_t c) {
        return simd::count_bytes(ptr, len, c);
    }
    static BYTE_WM_ALWAYS_INLINE size_t select_bytes(const uint8_t* ptr, size_t len, uint8_t c, uint32_t rem) {
        return simd::select_bytes(ptr, len, c, rem);
    }
    static BYTE_WM_ALWAYS_INLINE uint32_t raw_min_ge(const uint8_t* ptr, size_t len, uint8_t min_target) {
        return simd::raw_min_ge(ptr, len, min_target);
    }

    template <uint8_t MODE>
    static BYTE_WM_ALWAYS_INLINE uint64_t plane_word_t(const uint8_t* planes, size_t w, uint64_t m0, uint64_t m1, uint64_t m2) {
        if constexpr (MODE == MODE_TOP1) {
            return load_u64(planes + w * 8) ^ m0;
        } else if constexpr (MODE == MODE_TOP3) {
            const uint8_t* wp = planes + w * 16;
            return (load_u64(wp) ^ m0) & (load_u64(wp + 8) ^ m1);
        } else {
            const uint8_t* wp = planes + w * 24;
            return (load_u64(wp) ^ m0) & (load_u64(wp + 8) ^ m1) & (load_u64(wp + 16) ^ m2);
        }
    }

    template <uint8_t MODE>
    static BYTE_WM_ALWAYS_INLINE uint32_t plane_count_slice_t(const uint8_t* planes, size_t s, size_t e, uint8_t code) {
        if (s >= e) return 0;
        const uint64_t m0 = (code & 1) ? 0ULL : ~0ULL;
        const uint64_t m1 = (code & 2) ? 0ULL : ~0ULL;
        const uint64_t m2 = (code & 4) ? 0ULL : ~0ULL;
        const size_t w_start = s >> 6;
        const size_t w_end = (e - 1) >> 6;
        const uint64_t first_mask = ~0ULL << (s & 63);
        const uint64_t last_mask = ~0ULL >> ((64 - (e & 63)) & 63);
        if (w_start == w_end) {
            return static_cast<uint32_t>(_mm_popcnt_u64(plane_word_t<MODE>(planes, w_start, m0, m1, m2) & first_mask & last_mask));
        }
        uint32_t total = static_cast<uint32_t>(_mm_popcnt_u64(plane_word_t<MODE>(planes, w_start, m0, m1, m2) & first_mask));
        for (size_t w = w_start + 1; w < w_end; ++w) {
            total += static_cast<uint32_t>(_mm_popcnt_u64(plane_word_t<MODE>(planes, w, m0, m1, m2)));
        }
        total += static_cast<uint32_t>(_mm_popcnt_u64(plane_word_t<MODE>(planes, w_end, m0, m1, m2) & last_mask));
        return total;
    }

    static BYTE_WM_ALWAYS_INLINE uint32_t plane_count_slice(uint8_t mode, const uint8_t* planes,
                                                        size_t s, size_t e, uint8_t code) {
        if (mode == MODE_TOP1) return plane_count_slice_t<MODE_TOP1>(planes, s, e, code);
        if (mode == MODE_TOP3) return plane_count_slice_t<MODE_TOP3>(planes, s, e, code);
        return plane_count_slice_t<MODE_TOP7>(planes, s, e, code);
    }

    template <uint8_t MODE>
    static BYTE_WM_ALWAYS_INLINE bool plane_any_in_slice_t(const uint8_t* planes, size_t s, size_t e, uint8_t code) {
        if (s >= e) return false;
        const uint64_t m0 = (code & 1) ? 0ULL : ~0ULL;
        const uint64_t m1 = (code & 2) ? 0ULL : ~0ULL;
        const uint64_t m2 = (code & 4) ? 0ULL : ~0ULL;
        const size_t w_start = s >> 6;
        const size_t w_end = (e - 1) >> 6;
        const uint64_t first_mask = ~0ULL << (s & 63);
        const uint64_t last_mask = ~0ULL >> ((64 - (e & 63)) & 63);
        if (w_start == w_end) {
            return (plane_word_t<MODE>(planes, w_start, m0, m1, m2) & first_mask & last_mask) != 0;
        }
        if ((plane_word_t<MODE>(planes, w_start, m0, m1, m2) & first_mask) != 0) return true;
        for (size_t w = w_start + 1; w < w_end; ++w) {
            if (plane_word_t<MODE>(planes, w, m0, m1, m2) != 0) return true;
        }
        return (plane_word_t<MODE>(planes, w_end, m0, m1, m2) & last_mask) != 0;
    }

    static BYTE_WM_ALWAYS_INLINE bool plane_any_in_slice(uint8_t mode, const uint8_t* planes,
                                                     size_t s, size_t e, uint8_t code) {
        if (mode == MODE_TOP1) return plane_any_in_slice_t<MODE_TOP1>(planes, s, e, code);
        if (mode == MODE_TOP3) return plane_any_in_slice_t<MODE_TOP3>(planes, s, e, code);
        return plane_any_in_slice_t<MODE_TOP7>(planes, s, e, code);
    }

    template <uint8_t MODE>
    static BYTE_WM_ALWAYS_INLINE size_t plane_select_t(const uint8_t* planes, uint8_t code, uint32_t rem) {
        const uint64_t m0 = (code & 1) ? 0ULL : ~0ULL;
        const uint64_t m1 = (code & 2) ? 0ULL : ~0ULL;
        const uint64_t m2 = (code & 4) ? 0ULL : ~0ULL;
        for (size_t w = 0; w < W64; ++w) {
            uint64_t mask = plane_word_t<MODE>(planes, w, m0, m1, m2);
            uint32_t pop = static_cast<uint32_t>(_mm_popcnt_u64(mask));
            if (rem < pop) {
                return w * 64 + simd::select_in_word64(mask, rem);
            }
            rem -= pop;
        }
        return B_SIZE;
    }

    static BYTE_WM_ALWAYS_INLINE size_t plane_select(uint8_t mode, const uint8_t* planes, uint8_t code, uint32_t rem) {
        if (mode == MODE_TOP1) return plane_select_t<MODE_TOP1>(planes, code, rem);
        if (mode == MODE_TOP3) return plane_select_t<MODE_TOP3>(planes, code, rem);
        return plane_select_t<MODE_TOP7>(planes, code, rem);
    }

    template <uint8_t MODE>
    static BYTE_WM_ALWAYS_INLINE size_t plane_select_backward_t(const uint8_t* planes, uint8_t code, uint32_t rev_rem) {
        const uint64_t m0 = (code & 1) ? 0ULL : ~0ULL;
        const uint64_t m1 = (code & 2) ? 0ULL : ~0ULL;
        const uint64_t m2 = (code & 4) ? 0ULL : ~0ULL;
        for (size_t w = W64; w-- > 0;) {
            uint64_t mask = plane_word_t<MODE>(planes, w, m0, m1, m2);
            uint32_t pop = static_cast<uint32_t>(_mm_popcnt_u64(mask));
            if (rev_rem < pop) {
                return w * 64 + simd::select_in_word64(mask, pop - 1 - rev_rem);
            }
            rev_rem -= pop;
        }
        return B_SIZE;
    }

    static BYTE_WM_ALWAYS_INLINE size_t plane_select_backward(uint8_t mode, const uint8_t* planes, uint8_t code, uint32_t rev_rem) {
        if (mode == MODE_TOP1) return plane_select_backward_t<MODE_TOP1>(planes, code, rev_rem);
        if (mode == MODE_TOP3) return plane_select_backward_t<MODE_TOP3>(planes, code, rev_rem);
        return plane_select_backward_t<MODE_TOP7>(planes, code, rev_rem);
    }

    static BYTE_WM_ALWAYS_INLINE int find_in_palette(const uint8_t* pal, uint8_t num_pal, uint8_t c) {
        __m128i pv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pal));
        __m128i tv = _mm_set1_epi8(static_cast<char>(c));
        uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(pv, tv))) & ((1U << num_pal) - 1U);
        return mask ? __builtin_ctz(mask) : -1;
    }

    inline const uint32_t* sb_ptr(size_t sb) const { return superblocks.data() + sb * sigma; }
    inline const uint16_t* blk_ptr(size_t b) const { return blocks.data() + b * sigma; }

    inline uint8_t block_mode(size_t b) const { return static_cast<uint8_t>(blk_rel_meta[b] & 7U); }
    inline const uint8_t* block_begin(size_t b) const {
        return payload.data() + sb_payload_off[(b * B_SIZE) / S_SIZE] + (blk_rel_meta[b] & 0xFFF8U);
    }

    // Count occurrences of c in [s, e) within block b (0 <= s <= e <= B_SIZE)
    inline uint32_t count_in_block_slice(size_t b, size_t s, size_t e, uint8_t c) const {
        if (s >= e) return 0;
        const uint8_t mode = block_mode(b);
        const uint8_t* p = block_begin(b);

        if (mode == MODE_CONST) {
            return (p[0] == c) ? static_cast<uint32_t>(e - s) : 0U;
        }
        if (mode == MODE_RAW) {
            return count_bytes(p + s, e - s, c);
        }
        if (mode <= MODE_TOP7) {
            const uint8_t num_pal = static_cast<uint8_t>((1U << mode) - 1U);
            const uint8_t esc_code = num_pal;
            const uint8_t* planes = p + num_pal;
            int k = find_in_palette(p, num_pal, c);
            if (k >= 0) {
                return plane_count_slice(mode, planes, s, e, static_cast<uint8_t>(k));
            }
            const uint8_t* exc_hdr = planes + static_cast<size_t>(mode) * PLANE_BYTES;
            const size_t exc_len = load_u16(exc_hdr);
            if (exc_len == 0) return 0;
            const uint8_t* exc = exc_hdr + 2;
            if (s == 0) {
                uint32_t k_pre = plane_count_slice(mode, planes, 0, e, esc_code);
                return count_bytes(exc, k_pre, c);
            }
            if (e == B_SIZE) {
                uint32_t k_suf = plane_count_slice(mode, planes, s, B_SIZE, esc_code);
                return count_bytes(exc + (exc_len - k_suf), k_suf, c);
            }
            uint32_t k_pre = plane_count_slice(mode, planes, 0, s, esc_code);
            uint32_t k_mid = plane_count_slice(mode, planes, s, e, esc_code);
            return count_bytes(exc + k_pre, k_mid, c);
        }
        // MODE_SOARLE (SoA-RLE: uint16_t R, uint16_t run_end[R], uint8_t run_val[R])
        const uint16_t R = load_u16(p);
        const uint8_t* ends = p + 2;
        const uint8_t* vals = ends + static_cast<size_t>(R) * 2;
        if (R <= 32) {
            return simd::soarle_count_le32(ends, vals, R, s, e, c);
        }
        const uint16_t r_s = (s == 0) ? 0 : soarle_find_run(ends, R, static_cast<uint16_t>(s));
        const uint16_t r_e = (e == B_SIZE) ? static_cast<uint16_t>(R - 1)
                                           : soarle_find_run(ends, R, static_cast<uint16_t>(e - 1));
        if (r_s == r_e) {
            return (vals[r_s] == c) ? static_cast<uint32_t>(e - s) : 0U;
        }
        uint32_t total = 0;
        if (vals[r_s] == c) total += load_u16(ends + static_cast<size_t>(r_s) * 2) - static_cast<uint32_t>(s);
        if (vals[r_e] == c) total += static_cast<uint32_t>(e) - load_u16(ends + static_cast<size_t>(r_e - 1) * 2);
        return total + simd::soarle_count_mid(ends, vals, static_cast<size_t>(r_s) + 1, r_e, c);
    }

    inline uint32_t min_ge_in_block_slice(size_t b, size_t s, size_t e, uint8_t min_target) const {
        if (s >= e) return 256;
        const uint8_t mode = block_mode(b);
        const uint8_t* p = block_begin(b);

        if (mode == MODE_CONST) {
            return (p[0] >= min_target) ? static_cast<uint32_t>(p[0]) : 256U;
        }
        if (mode == MODE_RAW) {
            return raw_min_ge(p + s, e - s, min_target);
        }
        if (mode <= MODE_TOP7) {
            const uint8_t num_pal = static_cast<uint8_t>((1U << mode) - 1U);
            const uint8_t esc_code = num_pal;
            const uint8_t* planes = p + num_pal;
            uint32_t best = 256;
            for (uint8_t k = 0; k < num_pal; ++k) {
                uint8_t sym = p[k];
                if (sym >= min_target && sym < best) {
                    if (plane_any_in_slice(mode, planes, s, e, k)) {
                        best = sym;
                        if (best == min_target) return min_target;
                    }
                }
            }
            const uint8_t* exc_hdr = planes + static_cast<size_t>(mode) * PLANE_BYTES;
            if (load_u16(exc_hdr) > 0) {
                uint32_t k_mid = plane_count_slice(mode, planes, s, e, esc_code);
                if (k_mid > 0) {
                    uint32_t k_pre = plane_count_slice(mode, planes, 0, s, esc_code);
                    uint32_t exc_min = raw_min_ge(exc_hdr + 2 + k_pre, k_mid, min_target);
                    if (exc_min < best) best = exc_min;
                }
            }
            return best;
        }
        // MODE_SOARLE (SoA-RLE)
        const uint16_t R = load_u16(p);
        const uint8_t* ends = p + 2;
        const uint8_t* vals = ends + static_cast<size_t>(R) * 2;
        const uint16_t r_s = (s == 0) ? 0 : soarle_find_run(ends, R, static_cast<uint16_t>(s));
        const uint16_t r_e = (e == B_SIZE) ? static_cast<uint16_t>(R - 1)
                                           : soarle_find_run(ends, R, static_cast<uint16_t>(e - 1));
        return raw_min_ge(vals + r_s, static_cast<size_t>(r_e - r_s + 1), min_target);
    }

    static BYTE_WM_ALWAYS_INLINE void pack_seen_mask_or(const uint8_t seen[256], uint64_t present[4]) {
        simd::pack_seen_mask_or(seen, present);
    }

    inline void mark_present_in_block_slice(size_t b, size_t s, size_t e, uint64_t present[4]) const {
        if (s >= e) return;
        const uint8_t mode = block_mode(b);
        const uint8_t* p = block_begin(b);

        auto set_bit = [&](uint8_t sym) {
            present[sym >> 6] |= (1ULL << (sym & 63));
        };

        if (mode == MODE_CONST) {
            set_bit(p[0]);
            return;
        }
        if (mode == MODE_RAW) {
            if (e - s < 32) {
                for (size_t i = s; i < e; ++i) set_bit(p[i]);
                return;
            }
            alignas(32) uint8_t seen[256] = {};
            size_t i = s;
            for (; i + 4 <= e; i += 4) {
                seen[p[i]] = 1;
                seen[p[i + 1]] = 1;
                seen[p[i + 2]] = 1;
                seen[p[i + 3]] = 1;
            }
            for (; i < e; ++i) seen[p[i]] = 1;
            pack_seen_mask_or(seen, present);
            return;
        }
        if (mode <= MODE_TOP7) {
            const uint8_t num_pal = static_cast<uint8_t>((1U << mode) - 1U);
            const uint8_t esc_code = num_pal;
            const uint8_t* planes = p + num_pal;
            for (uint8_t k = 0; k < num_pal; ++k) {
                if (plane_any_in_slice(mode, planes, s, e, k)) set_bit(p[k]);
            }
            const uint8_t* exc_hdr = planes + static_cast<size_t>(mode) * PLANE_BYTES;
            if (load_u16(exc_hdr) > 0) {
                uint32_t k_mid = plane_count_slice(mode, planes, s, e, esc_code);
                if (k_mid > 0) {
                    uint32_t k_pre = plane_count_slice(mode, planes, 0, s, esc_code);
                    const uint8_t* exc = exc_hdr + 2 + k_pre;
                    for (uint32_t i = 0; i < k_mid; ++i) set_bit(exc[i]);
                }
            }
            return;
        }
        // MODE_SOARLE (SoA-RLE)
        const uint16_t R = load_u16(p);
        const uint8_t* ends = p + 2;
        const uint8_t* vals = ends + static_cast<size_t>(R) * 2;
        const uint16_t r_s = (s == 0) ? 0 : soarle_find_run(ends, R, static_cast<uint16_t>(s));
        const uint16_t r_e = (e == B_SIZE) ? static_cast<uint16_t>(R - 1)
                                           : soarle_find_run(ends, R, static_cast<uint16_t>(e - 1));
        const size_t cnt = static_cast<size_t>(r_e - r_s + 1);
        if (cnt < 32) {
            for (size_t r = r_s; r <= r_e; ++r) set_bit(vals[r]);
            return;
        }
        alignas(32) uint8_t seen[256] = {};
        size_t r = r_s;
        for (; r + 4 <= static_cast<size_t>(r_e) + 1; r += 4) {
            seen[vals[r]] = 1;
            seen[vals[r + 1]] = 1;
            seen[vals[r + 2]] = 1;
            seen[vals[r + 3]] = 1;
        }
        for (; r <= r_e; ++r) seen[vals[r]] = 1;
        pack_seen_mask_or(seen, present);
    }

    template <typename CountT>
    inline void accumulate_block_hist(size_t b, size_t s, size_t e, CountT* hist) const {
        if (s >= e) return;
        const uint8_t mode = block_mode(b);
        const uint8_t* p = block_begin(b);

        if (mode == MODE_CONST) {
            hist[p[0]] += static_cast<CountT>(e - s);
            return;
        }
        if (mode == MODE_RAW) {
            for (size_t i = s; i < e; ++i) hist[p[i]]++;
            return;
        }
        if (mode == MODE_TOP1) {
            const uint8_t* planes = p + 1;
            const uint32_t c0 = plane_count_slice_t<MODE_TOP1>(planes, s, e, 0);
            const uint32_t c_esc = static_cast<uint32_t>(e - s) - c0;
            hist[p[0]] += static_cast<CountT>(c0);
            if (c_esc > 0) {
                const uint8_t* exc_hdr = planes + PLANE_BYTES;
                const uint32_t k_pre = plane_count_slice_t<MODE_TOP1>(planes, 0, s, 1);
                const uint8_t* exc = exc_hdr + 2 + k_pre;
                for (uint32_t i = 0; i < c_esc; ++i) hist[exc[i]]++;
            }
            return;
        }
        if (mode <= MODE_TOP7) {
            const uint8_t num_pal = static_cast<uint8_t>((1U << mode) - 1U);
            const uint8_t esc_code = num_pal;
            const uint8_t* planes = p + num_pal;
            for (uint8_t k = 0; k < num_pal; ++k) {
                hist[p[k]] += static_cast<CountT>(plane_count_slice(mode, planes, s, e, k));
            }
            const uint8_t* exc_hdr = planes + static_cast<size_t>(mode) * PLANE_BYTES;
            if (load_u16(exc_hdr) > 0) {
                uint32_t k_mid = plane_count_slice(mode, planes, s, e, esc_code);
                if (k_mid > 0) {
                    uint32_t k_pre = plane_count_slice(mode, planes, 0, s, esc_code);
                    const uint8_t* exc = exc_hdr + 2 + k_pre;
                    for (uint32_t i = 0; i < k_mid; ++i) hist[exc[i]]++;
                }
            }
            return;
        }
        // MODE_SOARLE (SoA-RLE)
        const uint16_t R = load_u16(p);
        const uint8_t* ends = p + 2;
        const uint8_t* vals = ends + static_cast<size_t>(R) * 2;
        const uint16_t r_s = (s == 0) ? 0 : soarle_find_run(ends, R, static_cast<uint16_t>(s));
        const uint16_t r_e = (e == B_SIZE) ? static_cast<uint16_t>(R - 1)
                                           : soarle_find_run(ends, R, static_cast<uint16_t>(e - 1));
        if (r_s == r_e) {
            hist[vals[r_s]] += static_cast<CountT>(e - s);
            return;
        }
        uint16_t prev = load_u16(ends + static_cast<size_t>(r_s) * 2);
        hist[vals[r_s]] += static_cast<CountT>(prev - s);
        for (size_t r = static_cast<size_t>(r_s) + 1; r < r_e; ++r) {
            uint16_t cur = load_u16(ends + r * 2);
            hist[vals[r]] += static_cast<CountT>(cur - prev);
            prev = cur;
        }
        hist[vals[r_e]] += static_cast<CountT>(e - prev);
    }

    template <class T, class Alloc>
    static size_t write_pod_vec(const std::vector<T, Alloc>& vec, std::ostream& out) {
        size_t sz = vec.size();
        out.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
        size_t written = sizeof(sz);
        if (sz > 0) {
            out.write(reinterpret_cast<const char*>(vec.data()), sz * sizeof(T));
            written += sz * sizeof(T);
        }
        return written;
    }

    template <class T, class Alloc>
    static void read_pod_vec(std::vector<T, Alloc>& vec, std::istream& in) {
        size_t sz = 0;
        in.read(reinterpret_cast<char*>(&sz), sizeof(sz));
        vec.resize(sz);
        if (sz > 0) {
            in.read(reinterpret_cast<char*>(vec.data()), sz * sizeof(T));
        }
    }

public:
    static constexpr int default_multi_threshold = 6;
    size_t n = 0;
    uint16_t sigma = 256;
    std::vector<uint32_t, HugePageAllocator<uint32_t>> superblocks;
    std::vector<uint16_t, HugePageAllocator<uint16_t>> blocks;
    std::vector<uint64_t> sb_payload_off;
    std::vector<uint16_t, HugePageAllocator<uint16_t>> blk_rel_meta;
    std::vector<uint8_t, HugePageAllocator<uint8_t>> payload;

    void build(const std::vector<uint8_t>& input, uint32_t hrle_threshold_pct = 70) {
        n = input.size();
        if (n == 0) {
            sigma = 16;
            superblocks.assign(2 * sigma, 0);
            blocks.assign(2 * sigma, 0);
            sb_payload_off.assign(1, 0);
            blk_rel_meta.assign(1, 0);
            payload.assign(64, 0);
            return;
        }

        uint8_t max_byte = 0;
        for (uint8_t v : input) {
            if (v > max_byte) max_byte = v;
        }
        sigma = static_cast<uint16_t>(std::min<size_t>(256, ((static_cast<size_t>(max_byte) + 1 + 15) / 16) * 16));

        const size_t num_sb = (n + S_SIZE - 1) / S_SIZE;
        const size_t num_b = (n + B_SIZE - 1) / B_SIZE;
        superblocks.assign((num_sb + 2) * sigma, 0);
        blocks.assign((num_b + 2) * sigma, 0);
        sb_payload_off.assign(num_sb + 1, 0);
        blk_rel_meta.assign(num_b + 1, 0);
        payload.clear();
        payload.reserve(n / 2 + 1024);

        std::vector<uint32_t> running(sigma, 0);
        std::vector<uint32_t> sb_start(sigma, 0);

        std::array<uint8_t, 256> sym_order{};
        std::array<uint8_t, 256> sym_code{};

        uint64_t cur_sb_off = 0;
        for (size_t b = 0; b < num_b; ++b) {
            const size_t b_pos = b * B_SIZE;
            const size_t b_len = std::min(B_SIZE, n - b_pos);
            const uint8_t* src = input.data() + b_pos;

            // Pad payload to 8-byte alignment before each block
            if (payload.size() & 7U) {
                payload.resize((payload.size() + 7U) & ~size_t(7), 0);
            }

            if (b_pos % S_SIZE == 0) {
                size_t sb = b_pos / S_SIZE;
                std::memcpy(&superblocks[sb * sigma], running.data(), sigma * sizeof(uint32_t));
                sb_start = running;
                cur_sb_off = payload.size();
                sb_payload_off[sb] = cur_sb_off;
            }
            uint16_t* b_out = &blocks[b * sigma];
            for (size_t c = 0; c < sigma; ++c) {
                b_out[c] = static_cast<uint16_t>(running[c] - sb_start[c]);
            }

            uint32_t freq[256] = {};
            for (size_t i = 0; i < b_len; ++i) freq[src[i]]++;
            for (size_t c = 0; c < sigma; ++c) running[c] += freq[c];

            const uint16_t rel_off = static_cast<uint16_t>(payload.size() - cur_sb_off);

            if (b_len < B_SIZE) {
                blk_rel_meta[b] = static_cast<uint16_t>(rel_off | MODE_RAW);
                payload.insert(payload.end(), src, src + b_len);
                continue;
            }

            size_t distinct = 0;
            for (size_t c = 0; c < sigma; ++c) {
                if (freq[c] > 0) sym_order[distinct++] = static_cast<uint8_t>(c);
            }

            if (distinct == 1) {
                blk_rel_meta[b] = static_cast<uint16_t>(rel_off | MODE_CONST);
                payload.push_back(sym_order[0]);
                continue;
            }

            std::sort(sym_order.begin(), sym_order.begin() + distinct, [&](uint8_t a, uint8_t b_sym) {
                if (freq[a] != freq[b_sym]) return freq[a] > freq[b_sym];
                return a < b_sym;
            });

            auto top_sum = [&](size_t k) -> size_t {
                size_t lim = std::min(k, distinct);
                size_t s = 0;
                for (size_t i = 0; i < lim; ++i) s += freq[sym_order[i]];
                return s;
            };

            const size_t sz_top1 = 1 + PLANE_BYTES + 2 + (B_SIZE - top_sum(1));
            const size_t sz_top3 = 3 + 2 * PLANE_BYTES + 2 + (B_SIZE - top_sum(3));
            const size_t sz_top7 = 7 + 3 * PLANE_BYTES + 2 + (B_SIZE - top_sum(7));
            const size_t sz_raw = B_SIZE;

            uint8_t best_mode = MODE_RAW;
            size_t best_sz = sz_raw;
            if (sz_top1 < best_sz) { best_sz = sz_top1; best_mode = MODE_TOP1; }
            if (sz_top3 < best_sz) { best_sz = sz_top3; best_mode = MODE_TOP3; }
            if (sz_top7 < best_sz) { best_sz = sz_top7; best_mode = MODE_TOP7; }

            if (hrle_threshold_pct > 0) {
                uint16_t R = 1;
                for (size_t i = 1; i < B_SIZE; ++i) R += (src[i] != src[i - 1]);
                const size_t sz_soarle = 2 + static_cast<size_t>(R) * 3;
                if (sz_soarle * 100 < best_sz * hrle_threshold_pct) {
                    blk_rel_meta[b] = static_cast<uint16_t>(rel_off | MODE_SOARLE);
                    const size_t base_off = payload.size();
                    payload.resize(base_off + sz_soarle);
                    uint8_t* dst = payload.data() + base_off;
                    store_u16(dst, R);
                    uint8_t* ends_dst = dst + 2;
                    uint8_t* vals_dst = ends_dst + static_cast<size_t>(R) * 2;
                    size_t run_idx = 0;
                    for (size_t i = 1; i < B_SIZE; ++i) {
                        if (src[i] != src[i - 1]) {
                            store_u16(ends_dst + run_idx * 2, static_cast<uint16_t>(i));
                            vals_dst[run_idx] = src[i - 1];
                            ++run_idx;
                        }
                    }
                    store_u16(ends_dst + run_idx * 2, static_cast<uint16_t>(B_SIZE));
                    vals_dst[run_idx] = src[B_SIZE - 1];
                    continue;
                }
            }

            blk_rel_meta[b] = static_cast<uint16_t>(rel_off | best_mode);
            if (best_mode == MODE_RAW) {
                payload.insert(payload.end(), src, src + B_SIZE);
            } else {
                const uint8_t num_pal = static_cast<uint8_t>((1U << best_mode) - 1U);
                const uint8_t esc_code = num_pal;
                sym_code.fill(esc_code);
                for (uint8_t k = 0; k < num_pal; ++k) {
                    if (k < distinct) {
                        uint8_t s = sym_order[k];
                        payload.push_back(s);
                        sym_code[s] = k;
                    } else {
                        payload.push_back(sym_order[0]);
                    }
                }
                const size_t planes_off = payload.size();
                payload.resize(planes_off + static_cast<size_t>(best_mode) * PLANE_BYTES + 2, 0);
                uint8_t* planes = payload.data() + planes_off;

                std::vector<uint8_t> exc;
                exc.reserve(B_SIZE - top_sum(num_pal));
                for (size_t w = 0; w < W64; ++w) {
                    uint64_t w0 = 0, w1 = 0, w2 = 0;
                    const size_t base = w * 64;
                    for (size_t bit = 0; bit < 64; ++bit) {
                        uint8_t v = src[base + bit];
                        uint8_t code = sym_code[v];
                        if (code & 1) w0 |= (1ULL << bit);
                        if (code & 2) w1 |= (1ULL << bit);
                        if (code & 4) w2 |= (1ULL << bit);
                        if (code == esc_code) exc.push_back(v);
                    }
                    if (best_mode == MODE_TOP1) {
                        store_u64(planes + w * 8, w0);
                    } else if (best_mode == MODE_TOP3) {
                        store_u64(planes + w * 16, w0);
                        store_u64(planes + w * 16 + 8, w1);
                    } else {
                        store_u64(planes + w * 24, w0);
                        store_u64(planes + w * 24 + 8, w1);
                        store_u64(planes + w * 24 + 16, w2);
                    }
                }
                store_u16(planes + static_cast<size_t>(best_mode) * PLANE_BYTES, static_cast<uint16_t>(exc.size()));
                payload.insert(payload.end(), exc.begin(), exc.end());
            }
        }

        std::memcpy(&superblocks[num_sb * sigma], running.data(), sigma * sizeof(uint32_t));
        const size_t final_sb = (num_b * B_SIZE) / S_SIZE;
        uint16_t* final_b_ptr = &blocks[num_b * sigma];
        const uint32_t* final_sb_ptr = &superblocks[final_sb * sigma];
        for (size_t c = 0; c < sigma; ++c) {
            final_b_ptr[c] = static_cast<uint16_t>(running[c] - final_sb_ptr[c]);
        }

        sb_payload_off[num_sb] = payload.size();
        payload.resize(payload.size() + 64, 0);
    }

    inline uint32_t block_count(size_t b_idx, uint8_t c) const {
        if (__builtin_expect(c >= sigma, 0)) return 0;
        return superblocks[((b_idx * B_SIZE) / S_SIZE) * sigma + c] + blocks[b_idx * sigma + c];
    }

    inline uint8_t access(size_t idx) const {
        const size_t b = idx / B_SIZE;
        const size_t off = idx - b * B_SIZE;
        const uint8_t mode = block_mode(b);
        const uint8_t* p = block_begin(b);

        if (mode == MODE_CONST) return p[0];
        if (mode == MODE_RAW) return p[off];
        if (mode <= MODE_TOP7) {
            const uint8_t num_pal = static_cast<uint8_t>((1U << mode) - 1U);
            const uint8_t esc_code = num_pal;
            const uint8_t* planes = p + num_pal;
            const size_t w = off >> 6;
            const uint8_t bit = static_cast<uint8_t>(off & 63);
            uint8_t code = 0;
            if (mode == MODE_TOP1) {
                code = static_cast<uint8_t>((load_u64(planes + w * 8) >> bit) & 1ULL);
            } else if (mode == MODE_TOP3) {
                const uint8_t* wp = planes + w * 16;
                code = static_cast<uint8_t>(((load_u64(wp) >> bit) & 1ULL) |
                                            (((load_u64(wp + 8) >> bit) & 1ULL) << 1));
            } else {
                const uint8_t* wp = planes + w * 24;
                code = static_cast<uint8_t>(((load_u64(wp) >> bit) & 1ULL) |
                                            (((load_u64(wp + 8) >> bit) & 1ULL) << 1) |
                                            (((load_u64(wp + 16) >> bit) & 1ULL) << 2));
            }
            if (code < esc_code) return p[code];
            const uint8_t* exc = planes + static_cast<size_t>(mode) * PLANE_BYTES + 2;
            uint32_t k = plane_count_slice(mode, planes, 0, off, esc_code);
            return exc[k];
        }
        // MODE_SOARLE (SoA-RLE)
        const uint16_t R = load_u16(p);
        const uint8_t* ends = p + 2;
        const uint8_t* vals = ends + static_cast<size_t>(R) * 2;
        return vals[soarle_find_run(ends, R, static_cast<uint16_t>(off))];
    }

    inline uint32_t rank(uint8_t c, size_t idx) const {
        if (__builtin_expect(idx == 0 || n == 0 || c >= sigma, 0)) return 0;
        if (__builtin_expect(idx > n, 0)) idx = n;

        const size_t b_idx = idx / B_SIZE;
        const size_t offset = idx - b_idx * B_SIZE;

        const size_t sb_idx = idx / S_SIZE;
        const uint16_t meta = blk_rel_meta[b_idx];
        const uint8_t* blk_ptr_p = payload.data() + sb_payload_off[sb_idx] + (meta & 0xFFF8U);
        __builtin_prefetch(blk_ptr_p, 0, 1);
        const uint32_t sb_val = superblocks[sb_idx * sigma + c];
        const uint32_t base = sb_val + blocks[b_idx * sigma + c];
        if (offset == 0) return base;

        if ((b_idx + 1) * B_SIZE <= n) {
            const size_t next_b = b_idx + 1;
            const uint32_t next_sb = ((next_b * B_SIZE) % S_SIZE == 0)
                                         ? superblocks[(sb_idx + 1) * sigma + c]
                                         : sb_val;
            const uint32_t next = next_sb + blocks[next_b * sigma + c];
            if (base == next) return base;
            if (next - base == B_SIZE) return base + static_cast<uint32_t>(offset);
            if (offset > B_SIZE / 2) {
                return next - count_in_block_slice(b_idx, offset, B_SIZE, c);
            }
        }
        return base + count_in_block_slice(b_idx, 0, offset, c);
    }

    inline uint32_t rank_prefetch_next(
        uint8_t c, size_t idx,
        const CompressedByteRank* next_idx, uint8_t next_c, uint64_t cur_C) const {
        if (__builtin_expect(idx == 0 || c >= sigma, 0)) return 0;
        if (__builtin_expect(idx > n, 0)) idx = n;

        const size_t b_idx = idx / B_SIZE;
        const size_t offset = idx - b_idx * B_SIZE;
        const size_t sb_idx = idx / S_SIZE;

        const uint16_t meta = blk_rel_meta[b_idx];
        const uint8_t* blk_ptr_p = payload.data() + sb_payload_off[sb_idx] + (meta & 0xFFF8U);
        __builtin_prefetch(blk_ptr_p, 0, 1);

        const uint32_t sb_val = superblocks[sb_idx * sigma + c];
        const uint32_t base = sb_val + blocks[b_idx * sigma + c];

        if (next_idx) {
            next_idx->prefetch_rank_at(next_c, static_cast<size_t>(cur_C + base));
        }

        if (offset == 0) return base;

        if ((b_idx + 1) * B_SIZE <= n) {
            const size_t next_b = b_idx + 1;
            const uint32_t next_sb = ((next_b * B_SIZE) % S_SIZE == 0)
                                         ? superblocks[(sb_idx + 1) * sigma + c]
                                         : sb_val;
            const uint32_t next = next_sb + blocks[next_b * sigma + c];
            if (base == next) return base;
            if (next - base == B_SIZE) return base + static_cast<uint32_t>(offset);
            if (offset > B_SIZE / 2) {
                return next - count_in_block_slice(b_idx, offset, B_SIZE, c);
            }
        }
        return base + count_in_block_slice(b_idx, 0, offset, c);
    }

    inline uint32_t rank_prefetch_data(
        uint8_t c, size_t idx, const CompressedByteRank* next_idx, uint64_t cur_C) const {
        if (__builtin_expect(idx == 0 || c >= sigma, 0)) return 0;
        if (__builtin_expect(idx > n, 0)) idx = n;

        const size_t b_idx = idx / B_SIZE;
        const size_t offset = idx - b_idx * B_SIZE;
        const size_t sb_idx = idx / S_SIZE;

        const uint16_t meta = blk_rel_meta[b_idx];
        const uint8_t* blk_ptr_p = payload.data() + sb_payload_off[sb_idx] + (meta & 0xFFF8U);
        __builtin_prefetch(blk_ptr_p, 0, 1);

        const uint32_t sb_val = superblocks[sb_idx * sigma + c];
        const uint32_t base = sb_val + blocks[b_idx * sigma + c];

        if (next_idx) {
            const uint64_t est = cur_C + base;
            if (est < next_idx->n) {
                const size_t nb = static_cast<size_t>(est) / B_SIZE;
                const size_t nsb = static_cast<size_t>(est) / S_SIZE;
                const uint16_t nmeta = next_idx->blk_rel_meta[nb];
                const uint8_t* np = next_idx->payload.data() + next_idx->sb_payload_off[nsb] + (nmeta & 0xFFF8U);
                const size_t noff = static_cast<size_t>(est) - nb * B_SIZE;
                __builtin_prefetch(np + (((nmeta & 7U) == MODE_RAW) ? noff : 0), 0, 1);
            }
        }

        if (offset == 0) return base;

        if ((b_idx + 1) * B_SIZE <= n) {
            const size_t next_b = b_idx + 1;
            const uint32_t next_sb = ((next_b * B_SIZE) % S_SIZE == 0)
                                         ? superblocks[(sb_idx + 1) * sigma + c]
                                         : sb_val;
            const uint32_t next = next_sb + blocks[next_b * sigma + c];
            if (base == next) return base;
            if (next - base == B_SIZE) return base + static_cast<uint32_t>(offset);
            if (offset > B_SIZE / 2) {
                return next - count_in_block_slice(b_idx, offset, B_SIZE, c);
            }
        }
        return base + count_in_block_slice(b_idx, 0, offset, c);
    }

    inline uint32_t count_in_slice(size_t l, size_t r, uint8_t c) const {
        if (__builtin_expect(l > r || n == 0 || c >= sigma, 0)) return 0;
        if (r >= n) r = n - 1;
        if (l > r) return 0;

        const size_t b_l = l / B_SIZE;
        const size_t b_r = r / B_SIZE;
        if (b_l == b_r) {
            if ((b_l + 1) * B_SIZE <= n) {
                uint32_t diff = block_count(b_l + 1, c) - block_count(b_l, c);
                if (diff == 0) return 0;
                if (diff == B_SIZE) return static_cast<uint32_t>(r - l + 1);
            }
            return count_in_block_slice(b_l, l - b_l * B_SIZE, r - b_l * B_SIZE + 1, c);
        }

        uint32_t total = count_in_block_slice(b_l, l - b_l * B_SIZE, B_SIZE, c);
        if (b_r > b_l + 1) {
            total += block_count(b_r, c) - block_count(b_l + 1, c);
        }
        total += count_in_block_slice(b_r, 0, r - b_r * B_SIZE + 1, c);
        return total;
    }

    inline void prefetch_block_meta(uint8_t c, size_t idx) const {
        if (idx == 0 || idx > n || c >= sigma) return;
        const size_t b_idx = idx / B_SIZE;
        const size_t sb_idx = idx / S_SIZE;
        __builtin_prefetch(&superblocks[sb_idx * sigma + c], 0, 1);
        __builtin_prefetch(&blocks[b_idx * sigma + c], 0, 1);
        if ((b_idx + 1) * B_SIZE <= n) {
            __builtin_prefetch(&blocks[(b_idx + 1) * sigma + c], 0, 1);
        }
    }

    inline void prefetch_rank_at(uint8_t c, size_t idx) const {
        if (idx == 0 || idx > n || c >= sigma) return;
        const size_t b_idx = idx / B_SIZE;
        const size_t sb_idx = idx / S_SIZE;
        __builtin_prefetch(&superblocks[sb_idx * sigma + c], 0, 1);
        __builtin_prefetch(&blocks[b_idx * sigma + c], 0, 1);
        if ((b_idx + 1) * B_SIZE <= n) {
            __builtin_prefetch(&blocks[(b_idx + 1) * sigma + c], 0, 1);
        }
        if (idx < n) {
            const uint16_t meta = blk_rel_meta[b_idx];
            const uint8_t* p = payload.data() + sb_payload_off[sb_idx] + (meta & 0xFFF8U);
            const size_t offset = idx - b_idx * B_SIZE;
            const bool raw_bwd = ((meta & 7U) == MODE_RAW) & (offset > B_SIZE / 2) & ((b_idx + 1) * B_SIZE <= n);
            __builtin_prefetch(p + (raw_bwd ? offset : 0), 0, 1);
        }
    }

    inline void prefetch_rank_t0(uint8_t c, size_t idx) const {
        if (idx == 0 || idx > n || c >= sigma) return;
        const size_t b_idx = idx / B_SIZE;
        const size_t sb_idx = idx / S_SIZE;
        __builtin_prefetch(&superblocks[sb_idx * sigma + c], 0, 3);
        __builtin_prefetch(&blocks[b_idx * sigma + c], 0, 3);
        if ((b_idx + 1) * B_SIZE <= n) {
            __builtin_prefetch(&blocks[(b_idx + 1) * sigma + c], 0, 3);
        }
        if (idx < n) {
            const uint16_t meta = blk_rel_meta[b_idx];
            const uint8_t* p = payload.data() + sb_payload_off[sb_idx] + (meta & 0xFFF8U);
            const size_t offset = idx - b_idx * B_SIZE;
            const uint8_t* dp = ((meta & 7U) == MODE_RAW && offset > B_SIZE / 2 && (b_idx + 1) * B_SIZE <= n)
                                    ? (p + offset)
                                    : p;
            __builtin_prefetch(dp, 0, 3);
            __builtin_prefetch(dp + 64, 0, 3);
        }
    }

    // Count occurrences of c in [start, end) without extra block-count DRAM misses on short ranges.
    inline size_t count_in_range(uint8_t c, size_t start, size_t end) const {
        if (__builtin_expect(n == 0 || c >= sigma || start >= end, 0)) return 0;
        if (end > n) end = n;
        if (start >= end) return 0;
        const size_t b_s = start / B_SIZE;
        const size_t b_e = (end - 1) / B_SIZE;
        if (b_s == b_e) {
            return count_in_block_slice(b_s, start - b_s * B_SIZE, end - b_s * B_SIZE, c);
        }
        if (b_e == b_s + 1) {
            return count_in_block_slice(b_s, start - b_s * B_SIZE, B_SIZE, c) +
                   count_in_block_slice(b_e, 0, end - b_e * B_SIZE, c);
        }
        auto [rs, re] = rank_pair(c, start, end);
        return re - rs;
    }

    inline std::pair<size_t, size_t> rank_pair(uint8_t c, size_t l, size_t r_plus_1) const {
        if (__builtin_expect(n == 0 || c >= sigma, 0)) return {0, 0};
        if (r_plus_1 > n) r_plus_1 = n;
        if (__builtin_expect(l >= r_plus_1, 0)) {
            size_t rl = rank(c, l);
            return {rl, rl};
        }
        const bool same_blk = (l / B_SIZE == (r_plus_1 - 1) / B_SIZE || (r_plus_1 - l) <= 128);
        if (!same_blk) {
            prefetch_rank_at(c, r_plus_1);
        }
        const size_t rl = rank(c, l);
        if (same_blk) {
            return {rl, rl + count_in_slice(l, r_plus_1 - 1, c)};
        }
        return {rl, rank(c, r_plus_1)};
    }

    inline std::pair<size_t, size_t> rank_pair_prefetch_next(
        uint8_t c, size_t l, size_t r_plus_1,
        const CompressedByteRank* next_idx, uint8_t next_c, uint64_t cur_C) const {
        if (__builtin_expect(n == 0 || c >= sigma, 0)) return {0, 0};
        if (r_plus_1 > n) r_plus_1 = n;
        if (__builtin_expect(l >= r_plus_1, 0)) {
            size_t rl = rank_prefetch_next(c, l, next_idx, next_c, cur_C);
            return {rl, rl};
        }
        const bool same_blk = (l / B_SIZE == (r_plus_1 - 1) / B_SIZE || (r_plus_1 - l) <= 128);
        if (!same_blk) {
            prefetch_rank_at(c, r_plus_1);
        }
        const size_t rl = rank_prefetch_next(c, l, next_idx, next_c, cur_C);
        if (same_blk) {
            return {rl, rl + count_in_slice(l, r_plus_1 - 1, c)};
        }
        return {rl, rank_prefetch_next(c, r_plus_1, next_idx, next_c, cur_C)};
    }

    inline std::pair<size_t, size_t> rank_pair_prefetch_data(
        uint8_t c, size_t l, size_t r_plus_1,
        const CompressedByteRank* next_idx, uint64_t cur_C) const {
        if (__builtin_expect(n == 0 || c >= sigma, 0)) return {0, 0};
        if (r_plus_1 > n) r_plus_1 = n;
        if (__builtin_expect(l >= r_plus_1, 0)) {
            size_t rl = rank_prefetch_data(c, l, next_idx, cur_C);
            return {rl, rl};
        }
        const bool same_blk = (l / B_SIZE == (r_plus_1 - 1) / B_SIZE || (r_plus_1 - l) <= 128);
        if (!same_blk) {
            prefetch_rank_at(c, r_plus_1);
        }
        const size_t rl = rank_prefetch_data(c, l, next_idx, cur_C);
        if (same_blk) {
            return {rl, rl + count_in_slice(l, r_plus_1 - 1, c)};
        }
        return {rl, rank(c, r_plus_1)};
    }

    inline size_t select(uint8_t c, size_t k) const {
        if (__builtin_expect(n == 0, 0)) return 0;
        if (__builtin_expect(c >= sigma, 0)) return n;
        const size_t num_sb = (n + S_SIZE - 1) / S_SIZE;
        const uint32_t total_c = superblocks[num_sb * sigma + c];
        if (__builtin_expect(k >= total_c, 0)) return n;

        // Interpolation + exponential bracket + binary search over superblocks
        size_t sb = 0;
        const size_t stride = sigma;
        if (num_sb > 1) {
            size_t est = static_cast<size_t>((static_cast<uint64_t>(k) * num_sb) / total_c);
            if (est >= num_sb) est = num_sb - 1;
            size_t low_sb, high_sb;
            if (superblocks[est * stride + c] <= k) {
                low_sb = est;
                size_t step = 1;
                while (low_sb + step < num_sb && superblocks[(low_sb + step) * stride + c] <= k) {
                    low_sb += step;
                    step <<= 1;
                }
                high_sb = std::min(num_sb - 1, low_sb + step - 1);
                sb = low_sb;
                ++low_sb;
            } else {
                high_sb = est;
                size_t step = 1;
                while (high_sb > step && superblocks[(high_sb - step) * stride + c] > k) {
                    high_sb -= step;
                    step <<= 1;
                }
                low_sb = (high_sb > step) ? (high_sb - step) : 0;
                --high_sb;
                sb = low_sb;
            }
            while (low_sb <= high_sb) {
                size_t mid = low_sb + (high_sb - low_sb) / 2;
                if (superblocks[mid * stride + c] <= k) {
                    sb = mid;
                    low_sb = mid + 1;
                } else {
                    if (mid == 0) break;
                    high_sb = mid - 1;
                }
            }
        }

        const size_t start_b = sb * (S_SIZE / B_SIZE);
        const size_t num_b = (n + B_SIZE - 1) / B_SIZE;
        const size_t end_b = std::min((sb + 1) * (S_SIZE / B_SIZE), num_b);
        const uint32_t sb_base = superblocks[sb * stride + c];
        const uint32_t sb_total = superblocks[(sb + 1) * stride + c] - sb_base;
        const uint32_t k_rel = static_cast<uint32_t>(k - sb_base);

        // Interpolation + exponential bracket + binary search over blocks within superblock
        size_t b = start_b;
        const size_t num_blk = end_b - start_b;
        if (num_blk > 1 && sb_total > 0) {
            size_t est = start_b + static_cast<size_t>((k_rel * static_cast<uint32_t>(num_blk)) / sb_total);
            if (est >= end_b) est = end_b - 1;
            size_t low_b, high_b;
            if (blocks[est * stride + c] <= k_rel) {
                low_b = est;
                size_t step = 1;
                while (low_b + step < end_b && blocks[(low_b + step) * stride + c] <= k_rel) {
                    low_b += step;
                    step <<= 1;
                }
                high_b = std::min(end_b - 1, low_b + step - 1);
                b = low_b;
                ++low_b;
            } else {
                high_b = est;
                size_t step = 1;
                while (high_b > start_b + step && blocks[(high_b - step) * stride + c] > k_rel) {
                    high_b -= step;
                    step <<= 1;
                }
                low_b = (high_b > start_b + step) ? (high_b - step) : start_b;
                --high_b;
                b = low_b;
            }
            while (low_b <= high_b) {
                size_t mid = low_b + (high_b - low_b) / 2;
                if (blocks[mid * stride + c] <= k_rel) {
                    b = mid;
                    low_b = mid + 1;
                } else {
                    if (mid == start_b) break;
                    high_b = mid - 1;
                }
            }
        }

        const uint32_t cur_cnt = blocks[b * stride + c];
        const uint32_t next_cnt = (b + 1 < end_b)
            ? static_cast<uint32_t>(blocks[(b + 1) * stride + c])
            : sb_total;
        const uint32_t rem = k_rel - cur_cnt;
        const uint32_t blk_cnt = next_cnt - cur_cnt;
        const size_t base_pos = b * B_SIZE;
        const size_t b_len = std::min(B_SIZE, n - base_pos);
        const uint8_t mode = block_mode(b);
        const uint8_t* p = block_begin(b);

        if (mode == MODE_CONST) {
            return (p[0] == c && rem < b_len) ? (base_pos + rem) : n;
        }
        if (mode == MODE_RAW) {
            const size_t off = (rem * 2 < blk_cnt)
                ? select_bytes(p, b_len, c, rem)
                : simd::select_bytes_backward(p, b_len, c, blk_cnt - 1 - rem);
            return (off < b_len) ? (base_pos + off) : n;
        }
        if (mode <= MODE_TOP7) {
            const uint8_t num_pal = static_cast<uint8_t>((1U << mode) - 1U);
            const uint8_t esc_code = num_pal;
            const uint8_t* planes = p + num_pal;
            for (uint8_t code = 0; code < num_pal; ++code) {
                if (p[code] == c) {
                    const size_t off = (rem * 2 < blk_cnt)
                        ? plane_select(mode, planes, code, rem)
                        : plane_select_backward(mode, planes, code, blk_cnt - 1 - rem);
                    return (off < B_SIZE) ? (base_pos + off) : n;
                }
            }
            const uint8_t* exc_hdr = planes + static_cast<size_t>(mode) * PLANE_BYTES;
            const size_t exc_len = load_u16(exc_hdr);
            const size_t exc_idx = (rem * 2 < blk_cnt)
                ? select_bytes(exc_hdr + 2, exc_len, c, rem)
                : simd::select_bytes_backward(exc_hdr + 2, exc_len, c, blk_cnt - 1 - rem);
            if (exc_idx >= exc_len) return n;
            const size_t off = (exc_idx * 2 < exc_len)
                ? plane_select(mode, planes, esc_code, static_cast<uint32_t>(exc_idx))
                : plane_select_backward(mode, planes, esc_code, static_cast<uint32_t>(exc_len - 1 - exc_idx));
            return (off < B_SIZE) ? (base_pos + off) : n;
        }
        // MODE_SOARLE (SoA-RLE)
        const uint16_t R = load_u16(p);
        const uint8_t* ends = p + 2;
        const uint8_t* vals = ends + static_cast<size_t>(R) * 2;
        return simd::soarle_select_runs(ends, vals, R, c, rem, base_pos, n);
    }

    // Find the k_occ-th (0-indexed) occurrence of c within [start, end), or n if none.
    inline size_t select_in_range(uint8_t c, size_t start, size_t end, size_t k_occ) const {
        if (__builtin_expect(n == 0 || c >= sigma || start >= end || k_occ >= end - start, 0)) return n;
        const size_t b_s = start / B_SIZE;
        const size_t b_e = (end - 1) / B_SIZE;
        if (b_s == b_e) {
            const size_t base_pos = b_s * B_SIZE;
            const size_t s = start - base_pos;
            const size_t e = end - base_pos;
            const uint8_t mode = block_mode(b_s);
            const uint8_t* p = block_begin(b_s);
            if (mode == MODE_CONST) {
                return (p[0] == c && k_occ < (e - s)) ? (start + k_occ) : n;
            }
            if (mode == MODE_RAW) {
                const size_t off = select_bytes(p + s, e - s, c, static_cast<uint32_t>(k_occ));
                return (off < (e - s)) ? (start + off) : n;
            }
            if (mode <= MODE_TOP7) {
                const uint8_t num_pal = static_cast<uint8_t>((1U << mode) - 1U);
                const uint8_t esc_code = num_pal;
                const uint8_t* planes = p + num_pal;
                int code = find_in_palette(p, num_pal, c);
                if (code >= 0) {
                    const uint32_t k_pre = (s == 0) ? 0U : plane_count_slice(mode, planes, 0, s, static_cast<uint8_t>(code));
                    const size_t off = plane_select(mode, planes, static_cast<uint8_t>(code), k_pre + static_cast<uint32_t>(k_occ));
                    return (off < e) ? (base_pos + off) : n;
                }
                const uint8_t* exc_hdr = planes + static_cast<size_t>(mode) * PLANE_BYTES;
                const size_t exc_len = load_u16(exc_hdr);
                if (exc_len == 0) return n;
                const uint32_t k_pre = (s == 0) ? 0U : plane_count_slice(mode, planes, 0, s, esc_code);
                const uint32_t k_mid = plane_count_slice(mode, planes, s, e, esc_code);
                if (k_occ >= k_mid) return n;
                const size_t exc_off = select_bytes(exc_hdr + 2 + k_pre, k_mid, c, static_cast<uint32_t>(k_occ));
                if (exc_off >= k_mid) return n;
                const size_t off = plane_select(mode, planes, esc_code, k_pre + static_cast<uint32_t>(exc_off));
                return (off < e) ? (base_pos + off) : n;
            }
            // MODE_SOARLE (SoA-RLE)
            const uint16_t R = load_u16(p);
            const uint8_t* ends = p + 2;
            const uint8_t* vals = ends + static_cast<size_t>(R) * 2;
            uint16_t r = (s == 0) ? 0 : soarle_find_run(ends, R, static_cast<uint16_t>(s));
            uint32_t rem = static_cast<uint32_t>(k_occ);
            uint16_t prev = static_cast<uint16_t>(s);
            for (; r < R; ++r) {
                const uint16_t run_end = load_u16(ends + static_cast<size_t>(r) * 2);
                const uint16_t clipped_end = (run_end < e) ? run_end : static_cast<uint16_t>(e);
                if (vals[r] == c) {
                    const uint32_t run_len = static_cast<uint32_t>(clipped_end - prev);
                    if (rem < run_len) return base_pos + prev + rem;
                    rem -= run_len;
                }
                if (run_end >= e) break;
                prev = run_end;
            }
            return n;
        }
        auto [rs, re] = rank_pair(c, start, end);
        if (k_occ >= re - rs) return n;
        return select(c, rs + k_occ);
    }

    inline uint32_t simd_scan_min_ge(size_t l, size_t r, uint8_t min_target) const {
        if (__builtin_expect(l > r || n == 0 || min_target >= sigma, 0)) return 256;
        if (r >= n) r = n - 1;
        if (l > r) return 256;

        const size_t b_l = l / B_SIZE;
        const size_t b_r = r / B_SIZE;
        if (b_l == b_r) {
            return min_ge_in_block_slice(b_l, l - b_l * B_SIZE, r - b_l * B_SIZE + 1, min_target);
        }

        uint32_t best = min_ge_in_block_slice(b_l, l - b_l * B_SIZE, B_SIZE, min_target);
        if (best == min_target) return min_target;

        if (b_r > b_l + 1) {
            uint32_t mid_best = find_first_block_cand(b_l + 1, b_r, min_target, best);
            if (mid_best < best) {
                best = mid_best;
                if (best == min_target) return min_target;
            }
        }

        uint32_t right_best = min_ge_in_block_slice(b_r, 0, r - b_r * B_SIZE + 1, min_target);
        return std::min(best, right_best);
    }

    inline uint32_t find_first_block_cand(size_t b_start, size_t b_end,
                                          uint32_t cand_start, uint32_t cand_limit) const {
        const uint32_t eff_limit = std::min<uint32_t>(cand_limit, sigma);
        if (cand_start >= eff_limit) return cand_limit;

        const size_t sb_s_idx = (b_start * B_SIZE) / S_SIZE;
        const size_t sb_e_idx = (b_end * B_SIZE) / S_SIZE;
        const uint16_t* b_s = blk_ptr(b_start);
        const uint16_t* b_e = blk_ptr(b_end);

        uint32_t res = (sb_s_idx == sb_e_idx)
            ? simd::find_first_diff16(b_s, b_e, cand_start, eff_limit)
            : simd::find_first_diff32(sb_ptr(sb_s_idx), b_s, sb_ptr(sb_e_idx), b_e, cand_start, eff_limit);
        return (res == eff_limit) ? cand_limit : res;
    }

    inline void collect_present_bytes(size_t l, size_t r, uint64_t present[4]) const {
        present[0] = present[1] = present[2] = present[3] = 0;
        if (__builtin_expect(l > r || n == 0, 0)) return;
        if (r >= n) r = n - 1;
        if (l > r) return;

        const size_t b_l = l / B_SIZE;
        const size_t b_r = r / B_SIZE;
        if (b_l == b_r) {
            mark_present_in_block_slice(b_l, l - b_l * B_SIZE, r - b_l * B_SIZE + 1, present);
            return;
        }

        const size_t b_start = (l + B_SIZE - 1) / B_SIZE;
        const size_t b_end = (r + 1) / B_SIZE;
        if (l < b_start * B_SIZE) {
            mark_present_in_block_slice(b_l, l - b_l * B_SIZE, B_SIZE, present);
        }
        if (b_end * B_SIZE <= r) {
            mark_present_in_block_slice(b_r, 0, r - b_r * B_SIZE + 1, present);
        }

        if (b_end > b_start) {
            const size_t sb_start = (b_start * B_SIZE) / S_SIZE;
            const size_t sb_end = (b_end * B_SIZE) / S_SIZE;
            const uint16_t* b_s = blk_ptr(b_start);
            const uint16_t* b_e = blk_ptr(b_end);
            if (sb_start == sb_end) {
                simd::collect_diff_mask16(b_s, b_e, sigma, present);
            } else {
                simd::collect_diff_mask32(sb_ptr(sb_start), b_s, sb_ptr(sb_end), b_e, sigma, present);
            }
        }
    }

    inline void rank_all_at(size_t idx, uint32_t out_ranks[256]) const {
        if (__builtin_expect(idx == 0 || n == 0, 0)) {
            std::memset(out_ranks, 0, 256 * sizeof(uint32_t));
            return;
        }
        if (__builtin_expect(idx > n, 0)) idx = n;
        if (sigma < 256) {
            std::memset(out_ranks + sigma, 0, (256 - sigma) * sizeof(uint32_t));
        }

        const size_t b_idx = idx / B_SIZE;
        const size_t offset = idx - b_idx * B_SIZE;

        auto finish_hist = [&](size_t s, size_t e, bool subtract, const uint32_t* sb_cnt, const uint16_t* b_cnt) {
            alignas(32) uint16_t h[256] = {};
            accumulate_block_hist(b_idx, s, e, h);
            simd::rank_all_combine_1x(sb_cnt, b_cnt, h, sigma, subtract, out_ranks);
        };

        if (offset > B_SIZE / 2 && (b_idx + 1) * B_SIZE <= n) {
            const size_t next_b = b_idx + 1;
            const size_t next_pos = next_b * B_SIZE;
            finish_hist(offset, B_SIZE, true, sb_ptr(next_pos / S_SIZE), blk_ptr(next_b));
            return;
        }
        finish_hist(0, offset, false, sb_ptr(idx / S_SIZE), blk_ptr(b_idx));
    }

    inline int range_ranks(size_t l, size_t r, uint8_t syms[256],
                           uint32_t out_rl[256], uint32_t out_rr[256]) const {
        if (__builtin_expect(l > r || n == 0, 0)) return 0;
        if (__builtin_expect(r >= n, 0)) r = n - 1;
        const size_t b_l = l / B_SIZE;
        const size_t b_r = r / B_SIZE;
        if (b_l == b_r) {
            if (block_mode(b_l) == MODE_CONST) {
                const size_t sb = (b_l * B_SIZE) / S_SIZE;
                const uint8_t b = block_begin(b_l)[0];
                const uint32_t rl = sb_ptr(sb)[b] + blk_ptr(b_l)[b] + static_cast<uint32_t>(l - b_l * B_SIZE);
                syms[0] = b;
                out_rl[0] = rl;
                out_rr[0] = rl + static_cast<uint32_t>(r - l + 1);
                return 1;
            }
            const size_t len = r - l + 1;
            if (len <= 8) {
                uint8_t tmp[8];
                for (size_t i = 0; i < len; ++i) {
                    const uint8_t v = access(l + i);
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
                    const uint32_t rl = static_cast<uint32_t>(rank(b, l));
                    syms[k] = b;
                    out_rl[k] = rl;
                    out_rr[k] = rl + static_cast<uint32_t>(j - i);
                    ++k;
                    i = j;
                }
                return k;
            }
            alignas(32) uint16_t h[256] = {};
            accumulate_block_hist(b_l, l - b_l * B_SIZE, r - b_l * B_SIZE + 1, h);
            int k = 0;
            for (uint32_t b = 0; b < sigma; ++b) {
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
        for (uint32_t b = 0; b < sigma; ++b) {
            if (rr_all[b] > rl_all[b]) {
                syms[k] = static_cast<uint8_t>(b);
                out_rl[k] = rl_all[b];
                out_rr[k] = rr_all[b];
                ++k;
            }
        }
        return k;
    }

    inline void count_histogram_in_slice(size_t left, size_t right, uint32_t counts[256]) const {
        if (__builtin_expect(left > right || n == 0, 0)) return;
        if (right >= n) right = n - 1;
        if (left > right) return;

        const size_t b_l = left / B_SIZE;
        const size_t b_r = right / B_SIZE;
        if (b_l == b_r) {
            accumulate_block_hist(b_l, left - b_l * B_SIZE, right - b_l * B_SIZE + 1, counts);
            return;
        }

        const size_t b_start = (left + B_SIZE - 1) / B_SIZE;
        const size_t b_end = (right + 1) / B_SIZE;
        if (left < b_start * B_SIZE) {
            accumulate_block_hist(b_l, left - b_l * B_SIZE, B_SIZE, counts);
        }
        if (b_end * B_SIZE <= right) {
            accumulate_block_hist(b_r, 0, right - b_r * B_SIZE + 1, counts);
        }

        if (b_end > b_start) {
            const uint32_t* sb_s = sb_ptr((b_start * B_SIZE) / S_SIZE);
            const uint32_t* sb_e = sb_ptr((b_end * B_SIZE) / S_SIZE);
            const uint16_t* b_s = blk_ptr(b_start);
            const uint16_t* b_e = blk_ptr(b_end);
            for (uint32_t c = 0; c < sigma; ++c) {
                counts[c] += (sb_e[c] + b_e[c]) - (sb_s[c] + b_s[c]);
            }
        }
    }

    inline void count_buckets_in_slice(size_t left, size_t right, size_t shift,
                                       size_t num_buckets, uint64_t* res) const {
        if (__builtin_expect(left > right || n == 0 || num_buckets == 0, 0)) return;
        uint32_t counts[256] = {};
        count_histogram_in_slice(left, right, counts);
        const size_t limit = std::min<size_t>(8, num_buckets);
        for (uint32_t c = 0; c < sigma; ++c) {
            size_t part = c >> shift;
            if (part < limit) res[part] += counts[c];
        }
    }

    inline bool exists_in_block_slice(size_t b, size_t s, size_t e, uint8_t c) const {
        if (s >= e || c >= sigma) return false;
        const uint8_t mode = block_mode(b);
        const uint8_t* p = block_begin(b);

        if (mode == MODE_CONST) {
            return p[0] == c;
        }
        if (mode == MODE_RAW) {
            return simd::exists_byte_slice(p + s, e - s, c);
        }
        if (mode <= MODE_TOP7) {
            const uint8_t num_pal = static_cast<uint8_t>((1U << mode) - 1U);
            const uint8_t esc_code = num_pal;
            const uint8_t* planes = p + num_pal;
            int k = find_in_palette(p, num_pal, c);
            if (k >= 0) {
                return plane_any_in_slice(mode, planes, s, e, static_cast<uint8_t>(k));
            }
            const uint8_t* exc_hdr = planes + static_cast<size_t>(mode) * PLANE_BYTES;
            if (load_u16(exc_hdr) == 0) return false;
            uint32_t k_mid = plane_count_slice(mode, planes, s, e, esc_code);
            if (k_mid == 0) return false;
            uint32_t k_pre = (s == 0) ? 0U : plane_count_slice(mode, planes, 0, s, esc_code);
            return simd::exists_byte_slice(exc_hdr + 2 + k_pre, k_mid, c);
        }
        // MODE_SOARLE
        const uint16_t R = load_u16(p);
        const uint8_t* ends = p + 2;
        const uint8_t* vals = ends + static_cast<size_t>(R) * 2;
        const uint16_t r_s = (s == 0) ? 0 : soarle_find_run(ends, R, static_cast<uint16_t>(s));
        const uint16_t r_e = (e == B_SIZE) ? static_cast<uint16_t>(R - 1)
                                           : soarle_find_run(ends, R, static_cast<uint16_t>(e - 1));
        return simd::exists_byte_slice(vals + r_s, static_cast<size_t>(r_e - r_s + 1), c);
    }

    inline bool exists_in_range(size_t l, size_t r, uint8_t target) const {
        if (__builtin_expect(l > r || n == 0 || target >= sigma, 0)) return false;
        if (r >= n) r = n - 1;
        if (l > r) return false;

        const size_t b_l = l / B_SIZE;
        const size_t b_r = r / B_SIZE;
        if (b_l == b_r) {
            if ((b_l + 1) * B_SIZE <= n) {
                uint32_t diff = block_count(b_l + 1, target) - block_count(b_l, target);
                if (diff == 0) return false;
                if (diff == B_SIZE) return true;
            }
            return exists_in_block_slice(b_l, l - b_l * B_SIZE, r - b_l * B_SIZE + 1, target);
        }

        const size_t b_start = (l + B_SIZE - 1) / B_SIZE;
        const size_t b_end = (r + 1) / B_SIZE;
        if (b_end > b_start && block_count(b_end, target) > block_count(b_start, target)) {
            return true;
        }
        if (l < b_start * B_SIZE && exists_in_block_slice(b_l, l - b_l * B_SIZE, B_SIZE, target)) {
            return true;
        }
        if (b_end * B_SIZE <= r && exists_in_block_slice(b_r, 0, r - b_r * B_SIZE + 1, target)) {
            return true;
        }
        return false;
    }

    inline void collect_present_first(size_t l, size_t r, uint64_t present[4]) const {
        collect_present_bytes(l, r, present);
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

        // Mask off any symbols >= sigma immediately
        if (sigma < 256) {
            for (int w = 0; w < 4; ++w) {
                uint32_t base = static_cast<uint32_t>(w * 64);
                if (base >= sigma) {
                    common[w] = 0;
                } else if (base + 64 > sigma) {
                    common[w] &= (1ULL << (sigma - base)) - 1ULL;
                }
            }
            if ((common[0] | common[1] | common[2] | common[3]) == 0) return false;
        }

        const size_t b_l = l / B_SIZE;
        const size_t b_r = r / B_SIZE;

        // Single block: decode block once and intersect (avoids re-decoding per candidate)
        if (b_l == b_r) {
            alignas(32) uint64_t p[4] = {0, 0, 0, 0};
            mark_present_in_block_slice(b_l, l - b_l * B_SIZE, r - b_l * B_SIZE + 1, p);
            return simd::intersect_mask256(common, p);
        }

        const int pop = __builtin_popcountll(common[0]) + __builtin_popcountll(common[1]) +
                        __builtin_popcountll(common[2]) + __builtin_popcountll(common[3]);

        // Multi-block sparse candidate set (<= 4): O(1) block_count check + boundary check only!
        if (pop <= 4) {
            for (int w = 0; w < 4; ++w) {
                uint64_t m = common[w];
                while (m) {
                    int bit = __builtin_ctzll(m);
                    uint8_t c = static_cast<uint8_t>(w * 64 + bit);
                    if (!exists_in_range(l, r, c)) {
                        common[w] &= ~(1ULL << bit);
                    }
                    m &= m - 1;
                }
            }
            return (common[0] | common[1] | common[2] | common[3]) != 0;
        }

        // Multi-block: block-first + word-skipping + tail-skipping!
        const size_t b_start = (l + B_SIZE - 1) / B_SIZE;
        const size_t b_end = (r + 1) / B_SIZE;
        alignas(32) uint64_t block_present[4] = {0, 0, 0, 0};

        if (b_end > b_start) {
            const size_t sb_start = (b_start * B_SIZE) / S_SIZE;
            const size_t sb_end = (b_end * B_SIZE) / S_SIZE;
            const uint16_t* b_s = blk_ptr(b_start);
            const uint16_t* b_e = blk_ptr(b_end);
            if (sb_start == sb_end) {
                simd::collect_diff_mask16(b_s, b_e, sigma, block_present, common);
            } else {
                simd::collect_diff_mask32(sb_ptr(sb_start), b_s, sb_ptr(sb_end), b_e, sigma, block_present, common);
            }
        }

        alignas(32) uint64_t miss_arr[4];
        if (simd::compute_missing_mask256(common, block_present, miss_arr)) return true;

        const int n_miss = __builtin_popcountll(miss_arr[0]) + __builtin_popcountll(miss_arr[1]) +
                           __builtin_popcountll(miss_arr[2]) + __builtin_popcountll(miss_arr[3]);
        if (n_miss <= 4) {
            for (int w = 0; w < 4; ++w) {
                uint64_t m = miss_arr[w];
                while (m) {
                    int bit = __builtin_ctzll(m);
                    uint8_t c = static_cast<uint8_t>(w * 64 + bit);
                    bool found = (l < b_start * B_SIZE && exists_in_block_slice(b_l, l - b_l * B_SIZE, B_SIZE, c)) ||
                                 (b_end * B_SIZE <= r && exists_in_block_slice(b_r, 0, r - b_r * B_SIZE + 1, c));
                    if (!found) common[w] &= ~(1ULL << bit);
                    m &= m - 1;
                }
            }
            return (common[0] | common[1] | common[2] | common[3]) != 0;
        }

        if (l < b_start * B_SIZE) {
            mark_present_in_block_slice(b_l, l - b_l * B_SIZE, B_SIZE, block_present);
        }
        if (b_end * B_SIZE <= r) {
            mark_present_in_block_slice(b_r, 0, r - b_r * B_SIZE + 1, block_present);
        }
        return simd::intersect_mask256(common, block_present);
    }

    inline void count_multi_in_block_slice(size_t b, size_t s, size_t e,
                                           const uint8_t* syms, int m, uint32_t* out) const {
        if (s >= e) {
            std::memset(out, 0, static_cast<size_t>(m) * sizeof(uint32_t));
            return;
        }
        const uint8_t mode = block_mode(b);
        const uint8_t* p = block_begin(b);

        if (mode == MODE_CONST) {
            const uint8_t v = p[0];
            const uint32_t len = static_cast<uint32_t>(e - s);
            for (int t = 0; t < m; ++t) out[t] = (syms[t] == v) ? len : 0U;
            return;
        }
        if (mode == MODE_RAW) {
            const uint8_t* ptr = p + s;
            const size_t len = e - s;
            int t = 0;
            for (; t + 4 <= m; t += 4) simd::count_bytes_multi4(ptr, len, syms + t, out + t);
            if (t + 2 <= m) {
                simd::count_bytes_multi2(ptr, len, syms[t], syms[t + 1], out[t], out[t + 1]);
                t += 2;
            }
            if (t < m) out[t] = count_bytes(ptr, len, syms[t]);
            return;
        }
        if (mode <= MODE_TOP7) {
            const uint8_t num_pal = static_cast<uint8_t>((1U << mode) - 1U);
            const uint8_t esc_code = num_pal;
            const uint8_t* planes = p + num_pal;
            const uint8_t* exc_hdr = planes + static_cast<size_t>(mode) * PLANE_BYTES;
            const size_t exc_len = load_u16(exc_hdr);

            uint8_t exc_syms[16];
            int exc_orig[16];
            int n_exc = 0;

            for (int t = 0; t < m; ++t) {
                int k = find_in_palette(p, num_pal, syms[t]);
                if (k >= 0) {
                    out[t] = plane_count_slice(mode, planes, s, e, static_cast<uint8_t>(k));
                } else if (exc_len == 0) {
                    out[t] = 0;
                } else {
                    exc_syms[n_exc] = syms[t];
                    exc_orig[n_exc] = t;
                    ++n_exc;
                }
            }
            if (n_exc > 0) {
                const uint8_t* exc = exc_hdr + 2;
                const uint8_t* slice_ptr;
                uint32_t slice_len;
                if (s == 0) {
                    slice_ptr = exc;
                    slice_len = plane_count_slice(mode, planes, 0, e, esc_code);
                } else if (e == B_SIZE) {
                    slice_len = plane_count_slice(mode, planes, s, B_SIZE, esc_code);
                    slice_ptr = exc + (exc_len - slice_len);
                } else {
                    uint32_t k_pre = plane_count_slice(mode, planes, 0, s, esc_code);
                    slice_len = plane_count_slice(mode, planes, s, e, esc_code);
                    slice_ptr = exc + k_pre;
                }
                uint32_t exc_cnt[16];
                int t = 0;
                for (; t + 4 <= n_exc; t += 4) simd::count_bytes_multi4(slice_ptr, slice_len, exc_syms + t, exc_cnt + t);
                if (t + 2 <= n_exc) {
                    simd::count_bytes_multi2(slice_ptr, slice_len, exc_syms[t], exc_syms[t + 1], exc_cnt[t], exc_cnt[t + 1]);
                    t += 2;
                }
                if (t < n_exc) exc_cnt[t] = count_bytes(slice_ptr, slice_len, exc_syms[t]);
                for (int j = 0; j < n_exc; ++j) out[exc_orig[j]] = exc_cnt[j];
            }
            return;
        }
        // MODE_SOARLE: decode r_s, r_e once and count all m symbols in one pass
        const uint16_t R = load_u16(p);
        const uint8_t* ends = p + 2;
        const uint8_t* vals = ends + static_cast<size_t>(R) * 2;
        const uint16_t r_s = (s == 0) ? 0 : soarle_find_run(ends, R, static_cast<uint16_t>(s));
        const uint16_t r_e = (e == B_SIZE) ? static_cast<uint16_t>(R - 1)
                                           : soarle_find_run(ends, R, static_cast<uint16_t>(e - 1));
        if (r_s == r_e) {
            const uint8_t v = vals[r_s];
            const uint32_t len = static_cast<uint32_t>(e - s);
            for (int t = 0; t < m; ++t) out[t] = (syms[t] == v) ? len : 0U;
            return;
        }
        uint16_t hist[256] = {};
        uint16_t prev = load_u16(ends + static_cast<size_t>(r_s) * 2);
        hist[vals[r_s]] += static_cast<uint16_t>(prev - s);
        for (size_t r = static_cast<size_t>(r_s) + 1; r < r_e; ++r) {
            uint16_t cur = load_u16(ends + r * 2);
            hist[vals[r]] += static_cast<uint16_t>(cur - prev);
            prev = cur;
        }
        hist[vals[r_e]] += static_cast<uint16_t>(e - prev);
        for (int t = 0; t < m; ++t) out[t] = hist[syms[t]];
    }

    inline void rank_multi_at(size_t pos, const uint8_t* syms, int m, uint32_t* out) const {
        if (__builtin_expect(pos == 0 || n == 0, 0)) {
            std::memset(out, 0, static_cast<size_t>(m) * sizeof(uint32_t));
            return;
        }
        if (__builtin_expect(pos > n, 0)) pos = n;

        const size_t b_idx = pos / B_SIZE;
        const size_t offset = pos - b_idx * B_SIZE;
        const size_t sb_idx = pos / S_SIZE;
        const uint32_t* sb_cur = sb_ptr(sb_idx);
        const uint16_t* b_cur = blk_ptr(b_idx);

        if (offset == 0) {
            for (int t = 0; t < m; ++t) {
                uint8_t c = syms[t];
                out[t] = (c < sigma) ? (sb_cur[c] + b_cur[c]) : 0U;
            }
            return;
        }

        const bool has_full_block = ((b_idx + 1) * B_SIZE <= n);
        const bool backward = (offset > B_SIZE / 2 && has_full_block);

        uint8_t act_syms[16];
        int act_orig[16];
        uint32_t act_ref[16];
        int n_act = 0;

        if (has_full_block) {
            const size_t next_b = b_idx + 1;
            const uint32_t* sb_next = ((next_b * B_SIZE) % S_SIZE == 0) ? sb_ptr(sb_idx + 1) : sb_cur;
            const uint16_t* b_next = blk_ptr(next_b);

            for (int t = 0; t < m; ++t) {
                uint8_t c = syms[t];
                if (c >= sigma) {
                    out[t] = 0;
                    continue;
                }
                const uint32_t base = sb_cur[c] + b_cur[c];
                const uint32_t next = sb_next[c] + b_next[c];
                if (base == next) {
                    out[t] = base;
                } else if (next - base == B_SIZE) {
                    out[t] = base + static_cast<uint32_t>(offset);
                } else {
                    act_syms[n_act] = c;
                    act_orig[n_act] = t;
                    act_ref[n_act] = backward ? next : base;
                    ++n_act;
                }
            }
            if (n_act == 0) return;

            uint32_t cnt[16];
            if (backward) {
                count_multi_in_block_slice(b_idx, offset, B_SIZE, act_syms, n_act, cnt);
                for (int j = 0; j < n_act; ++j) out[act_orig[j]] = act_ref[j] - cnt[j];
            } else {
                count_multi_in_block_slice(b_idx, 0, offset, act_syms, n_act, cnt);
                for (int j = 0; j < n_act; ++j) out[act_orig[j]] = act_ref[j] + cnt[j];
            }
            return;
        }

        // Trailing partial block
        uint32_t cnt[16];
        count_multi_in_block_slice(b_idx, 0, offset, syms, m, cnt);
        for (int t = 0; t < m; ++t) {
            uint8_t c = syms[t];
            out[t] = (c < sigma) ? (sb_cur[c] + b_cur[c] + cnt[t]) : 0U;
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
        const size_t b_l = l / B_SIZE;
        const size_t b_r = (r_plus_1 - 1) / B_SIZE;
        if (b_l == b_r) {
            uint32_t cnt[16];
            count_multi_in_block_slice(b_l, l - b_l * B_SIZE, r_plus_1 - b_l * B_SIZE, syms, m, cnt);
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
        if (l / B_SIZE == (r_plus_1 - 1) / B_SIZE && span <= dist_r) {
            std::memcpy(out_r, out_l, 256 * sizeof(uint32_t));
            const size_t b_l = l / B_SIZE;
            accumulate_block_hist(b_l, l - b_l * B_SIZE, r_plus_1 - b_l * B_SIZE, out_r);
            return;
        }
        rank_all_at(r_plus_1, out_r);
    }

    inline void prefetch_data_at(size_t pos) const {
        if (pos < n) {
            __builtin_prefetch(&blk_rel_meta[pos / B_SIZE], 0, 1);
            __builtin_prefetch(&sb_payload_off[pos / S_SIZE], 0, 1);
        }
    }

    inline void prefetch_payload_at(size_t pos, bool is_range) const {
        if (pos < n) {
            const size_t blk = pos / B_SIZE;
            const uint8_t* p = block_begin(blk);
            __builtin_prefetch(p, 0, 1);
            if (block_mode(blk) == MODE_RAW) {
                __builtin_prefetch(p + (pos & (B_SIZE - 1)), 0, 1);
            }
            if (is_range) {
                __builtin_prefetch(blk_ptr(blk), 0, 1);
            }
        }
    }

    inline void prefetch_rank_endpoints(size_t l, size_t r_plus_1) const {
        auto pf = [&](size_t pos) {
            if (pos == 0 || pos > n) return;
            const size_t b_idx = pos / B_SIZE;
            const size_t sb_idx = pos / S_SIZE;
            __builtin_prefetch(&blk_rel_meta[b_idx], 0, 1);
            __builtin_prefetch(&sb_payload_off[sb_idx], 0, 1);
            __builtin_prefetch(blk_ptr(b_idx), 0, 1);
        };
        pf(l);
        pf(r_plus_1);
    }

    size_t serialize(std::ostream& out) const {
        size_t written = 0;
        out.write(reinterpret_cast<const char*>(&n), sizeof(n));
        written += sizeof(n);
        out.write(reinterpret_cast<const char*>(&sigma), sizeof(sigma));
        written += sizeof(sigma);
        written += write_pod_vec(superblocks, out);
        written += write_pod_vec(blocks, out);
        written += write_pod_vec(sb_payload_off, out);
        written += write_pod_vec(blk_rel_meta, out);
        written += write_pod_vec(payload, out);
        return written;
    }

    void load(std::istream& in) {
        in.read(reinterpret_cast<char*>(&n), sizeof(n));
        in.read(reinterpret_cast<char*>(&sigma), sizeof(sigma));
        read_pod_vec(superblocks, in);
        read_pod_vec(blocks, in);
        read_pod_vec(sb_payload_off, in);
        read_pod_vec(blk_rel_meta, in);
        read_pod_vec(payload, in);
    }

    size_t space_bytes() const {
        return superblocks.size() * sizeof(uint32_t) +
               blocks.size() * sizeof(uint16_t) +
               sb_payload_off.size() * sizeof(uint64_t) +
               blk_rel_meta.size() * sizeof(uint16_t) +
               payload.size();
    }
};

} // namespace byte_wm::detail

#undef BYTE_WM_ALWAYS_INLINE
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif // BYTE_WM_BYTE_LEVEL_HPP
