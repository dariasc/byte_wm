/*
 * sse4_kernels.hpp
 *
 * Shared SSE4.1 + POPCNT SIMD kernels for byte_wm block handling.
 */

#ifndef BYTE_WM_SIMD_SSE4_KERNELS_HPP
#define BYTE_WM_SIMD_SSE4_KERNELS_HPP

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define BYTE_WM_SIMD_INLINE __attribute__((always_inline)) inline
#else
#define BYTE_WM_SIMD_INLINE inline
#endif

namespace byte_wm::detail::simd {

static BYTE_WM_SIMD_INLINE uint32_t popcnt32(uint32_t x) {
    return static_cast<uint32_t>(__builtin_popcount(x));
}

static BYTE_WM_SIMD_INLINE uint32_t select_in_word32(uint32_t w, uint32_t r) {
    for (uint32_t k = 0; k < r; ++k) w &= w - 1;
    return static_cast<uint32_t>(__builtin_ctz(w));
}

static BYTE_WM_SIMD_INLINE size_t select_in_word64(uint64_t w, uint32_t r) {
    for (uint32_t k = 0; k < r; ++k) w &= w - 1;
    return static_cast<size_t>(__builtin_ctzll(w));
}

static BYTE_WM_SIMD_INLINE uint16_t load_u16_le(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static BYTE_WM_SIMD_INLINE uint32_t hsum_epi8(__m128i acc) {
    __m128i sums = _mm_sad_epu8(acc, _mm_setzero_si128());
    return static_cast<uint32_t>(_mm_cvtsi128_si64(sums) + _mm_extract_epi64(sums, 1));
}

static BYTE_WM_SIMD_INLINE uint32_t count_bytes(const uint8_t* ptr, size_t len, uint8_t c) {
    if (len == 0) return 0;
    const __m128i tgt = _mm_set1_epi8(static_cast<char>(c));
    const __m128i zero = _mm_setzero_si128();
    uint32_t total = 0;
    size_t i = 0;
    while (i + 16 <= len) {
        __m128i acc = zero;
        const size_t lim = std::min(len, i + 16 * 255);
        for (; i + 16 <= lim; i += 16) {
            acc = _mm_sub_epi8(acc, _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + i)), tgt));
        }
        total += hsum_epi8(acc);
    }
    if (i < len) {
        const size_t rem = len - i;
        uint32_t mask = static_cast<uint32_t>(
            _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + i)), tgt)));
        total += popcnt32(mask & ((1U << rem) - 1U));
    }
    return total;
}

static BYTE_WM_SIMD_INLINE void count_bytes_multi2(const uint8_t* ptr, size_t len,
                                                   uint8_t s0, uint8_t s1, uint32_t& o0, uint32_t& o1) {
    o0 = count_bytes(ptr, len, s0);
    o1 = count_bytes(ptr, len, s1);
}

static BYTE_WM_SIMD_INLINE void count_bytes_multi4(const uint8_t* ptr, size_t len,
                                                   const uint8_t syms[4], uint32_t out[4]) {
    for (int t = 0; t < 4; ++t) out[t] = count_bytes(ptr, len, syms[t]);
}

static BYTE_WM_SIMD_INLINE size_t select_bytes(const uint8_t* ptr, size_t len, uint8_t c, uint32_t rem) {
    const __m128i tgt = _mm_set1_epi8(static_cast<char>(c));
    size_t pos = 0;
    while (pos + 16 <= len) {
        uint32_t mask = static_cast<uint32_t>(
            _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + pos)), tgt)));
        uint32_t pop = popcnt32(mask);
        if (rem < pop) return pos + select_in_word32(mask, rem);
        rem -= pop;
        pos += 16;
    }
    while (pos < len) {
        if (ptr[pos] == c) {
            if (rem == 0) return pos;
            rem--;
        }
        pos++;
    }
    return len;
}

static BYTE_WM_SIMD_INLINE size_t select_bytes_backward(const uint8_t* ptr, size_t len, uint8_t c, uint32_t rev_rem) {
    const __m128i tgt = _mm_set1_epi8(static_cast<char>(c));
    size_t end = len;
    while (end >= 16) {
        end -= 16;
        uint32_t mask = static_cast<uint32_t>(
            _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + end)), tgt)));
        uint32_t pop = popcnt32(mask);
        if (rev_rem < pop) return end + select_in_word32(mask, pop - 1 - rev_rem);
        rev_rem -= pop;
    }
    while (end > 0) {
        --end;
        if (ptr[end] == c) {
            if (rev_rem == 0) return end;
            rev_rem--;
        }
    }
    return len;
}

static BYTE_WM_SIMD_INLINE __m128i filter_ge_u8(__m128i chunk, __m128i tgt, __m128i all_ff) {
    __m128i ge = _mm_cmpeq_epi8(_mm_max_epu8(chunk, tgt), chunk);
    return _mm_blendv_epi8(all_ff, chunk, ge);
}

static BYTE_WM_SIMD_INLINE uint32_t finish_min_ge(__m128i m128, const uint8_t* ptr, size_t len) {
    m128 = _mm_min_epu8(m128, _mm_srli_si128(m128, 8));
    m128 = _mm_min_epu8(m128, _mm_srli_si128(m128, 4));
    m128 = _mm_min_epu8(m128, _mm_srli_si128(m128, 2));
    m128 = _mm_min_epu8(m128, _mm_srli_si128(m128, 1));
    uint8_t mb = static_cast<uint8_t>(_mm_extract_epi8(m128, 0));
    if (mb < 255) return mb;
    return (std::memchr(ptr, 255, len) != nullptr) ? 255U : 256U;
}

static BYTE_WM_SIMD_INLINE uint32_t raw_min_ge(const uint8_t* ptr, size_t len, uint8_t min_target) {
    if (len == 0) return 256;
    const __m128i tgt = _mm_set1_epi8(static_cast<char>(min_target));
    const __m128i all_ff = _mm_set1_epi8(static_cast<char>(0xFF));
    if (len < 16) {
        const __m128i indices = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m128i chunk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
        __m128i in_range = _mm_cmpgt_epi8(_mm_set1_epi8(static_cast<char>(len)), indices);
        __m128i eq_tgt = _mm_and_si128(in_range, _mm_cmpeq_epi8(chunk, tgt));
        if (!_mm_testz_si128(eq_tgt, eq_tgt)) return min_target;
        __m128i ge = _mm_cmpeq_epi8(_mm_max_epu8(chunk, tgt), chunk);
        return finish_min_ge(_mm_blendv_epi8(all_ff, chunk, _mm_and_si128(in_range, ge)), ptr, len);
    }
    __m128i acc = all_ff;
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + i));
        __m128i eq = _mm_cmpeq_epi8(c0, tgt);
        if (!_mm_testz_si128(eq, eq)) return min_target;
        acc = _mm_min_epu8(acc, filter_ge_u8(c0, tgt, all_ff));
    }
    if (i < len) {
        __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + len - 16));
        __m128i eq = _mm_cmpeq_epi8(c0, tgt);
        if (!_mm_testz_si128(eq, eq)) return min_target;
        acc = _mm_min_epu8(acc, filter_ge_u8(c0, tgt, all_ff));
    }
    return finish_min_ge(acc, ptr, len);
}

static BYTE_WM_SIMD_INLINE bool exists_byte_slice(const uint8_t* ptr, size_t len, uint8_t target) {
    if (len == 0) return false;
    const __m128i tgt = _mm_set1_epi8(static_cast<char>(target));
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        __m128i eq = _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + i)), tgt);
        if (!_mm_testz_si128(eq, eq)) return true;
    }
    if (i < len) {
        uint32_t mask = static_cast<uint32_t>(
            _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + i)), tgt)));
        if (mask & ((1U << (len - i)) - 1U)) return true;
    }
    return false;
}

static BYTE_WM_SIMD_INLINE uint32_t exists_multi_slice(const uint8_t* ptr, size_t len,
                                                       const uint8_t* syms, int cnt, uint32_t found_mask) {
    const uint32_t all_found = (1U << cnt) - 1U;
    if (len == 0 || found_mask == all_found) return found_mask;
    if (cnt == 1) return exists_byte_slice(ptr, len, syms[0]) ? 1U : 0U;
    for (int t = 0; t < cnt; ++t) {
        if (!(found_mask & (1U << t)) && exists_byte_slice(ptr, len, syms[t])) {
            found_mask |= (1U << t);
        }
    }
    return found_mask;
}

static BYTE_WM_SIMD_INLINE void pack_seen_mask(const uint8_t seen[256], uint64_t present[4]) {
    const __m128i zero = _mm_setzero_si128();
    for (int w = 0; w < 4; ++w) {
        uint64_t m = 0;
        for (int j = 0; j < 4; ++j) {
            __m128i v = _mm_load_si128(reinterpret_cast<const __m128i*>(seen + w * 64 + j * 16));
            uint64_t mj = (~static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, zero)))) & 0xFFFFU;
            m |= mj << (j * 16);
        }
        present[w] = m;
    }
}

static BYTE_WM_SIMD_INLINE void pack_seen_mask_or(const uint8_t seen[256], uint64_t present[4]) {
    const __m128i zero = _mm_setzero_si128();
    for (int w = 0; w < 4; ++w) {
        uint64_t m = 0;
        for (int j = 0; j < 4; ++j) {
            __m128i v = _mm_load_si128(reinterpret_cast<const __m128i*>(seen + w * 64 + j * 16));
            uint64_t mj = (~static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, zero)))) & 0xFFFFU;
            m |= mj << (j * 16);
        }
        present[w] |= m;
    }
}

static BYTE_WM_SIMD_INLINE bool intersect_mask256(uint64_t common[4], const uint64_t other[4]) {
    common[0] &= other[0];
    common[1] &= other[1];
    common[2] &= other[2];
    common[3] &= other[3];
    return (common[0] | common[1] | common[2] | common[3]) != 0;
}

static BYTE_WM_SIMD_INLINE bool compute_missing_mask256(const uint64_t common[4], const uint64_t block_present[4],
                                                        uint64_t miss_arr[4]) {
    for (int w = 0; w < 4; ++w) miss_arr[w] = common[w] & ~block_present[w];
    return (miss_arr[0] | miss_arr[1] | miss_arr[2] | miss_arr[3]) == 0;
}

static BYTE_WM_SIMD_INLINE uint32_t diff_mask16x8(const uint16_t* b_s, const uint16_t* b_e, uint32_t c0) {
    __m128i eq = _mm_cmpeq_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_s + c0)),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_e + c0)));
    return (~static_cast<uint32_t>(_mm_movemask_epi8(_mm_packs_epi16(eq, _mm_setzero_si128())))) & 0xFFU;
}

static BYTE_WM_SIMD_INLINE uint32_t diff_mask32x4(const uint32_t* sb_s, const uint16_t* b_s,
                                                  const uint32_t* sb_e, const uint16_t* b_e, uint32_t c0) {
    __m128i cs = _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb_s + c0)),
                               _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b_s + c0))));
    __m128i ce = _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb_e + c0)),
                               _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b_e + c0))));
    return (~static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(cs, ce))))) & 0xFU;
}

static BYTE_WM_SIMD_INLINE void collect_diff_mask16(const uint16_t* b_s, const uint16_t* b_e,
                                                    uint32_t sigma, uint64_t out[4],
                                                    const uint64_t* filter = nullptr) {
    for (uint32_t c = 0; c < sigma; c += 8) {
        if (filter && filter[c >> 6] == 0) continue;
        uint64_t m8 = static_cast<uint64_t>(diff_mask16x8(b_s, b_e, c));
        out[c >> 6] |= (m8 << (c & 63));
    }
}

static BYTE_WM_SIMD_INLINE void collect_diff_mask32(const uint32_t* sb_s, const uint16_t* b_s,
                                                    const uint32_t* sb_e, const uint16_t* b_e,
                                                    uint32_t sigma, uint64_t out[4],
                                                    const uint64_t* filter = nullptr) {
    for (uint32_t c = 0; c < sigma; c += 4) {
        if (filter && filter[c >> 6] == 0) continue;
        uint64_t m4 = static_cast<uint64_t>(diff_mask32x4(sb_s, b_s, sb_e, b_e, c));
        out[c >> 6] |= (m4 << (c & 63));
    }
}

static BYTE_WM_SIMD_INLINE uint32_t find_first_diff16(const uint16_t* b_s, const uint16_t* b_e,
                                                      uint32_t cand_start, uint32_t cand_limit) {
    uint32_t cand = cand_start;
    for (; cand + 8 <= cand_limit; cand += 8) {
        uint32_t m8 = diff_mask16x8(b_s, b_e, cand);
        if (m8 != 0) return cand + static_cast<uint32_t>(__builtin_ctz(m8));
    }
    for (; cand < cand_limit; ++cand) {
        if (b_e[cand] > b_s[cand]) return cand;
    }
    return cand_limit;
}

static BYTE_WM_SIMD_INLINE uint32_t find_first_diff32(const uint32_t* sb_s, const uint16_t* b_s,
                                                      const uint32_t* sb_e, const uint16_t* b_e,
                                                      uint32_t cand_start, uint32_t cand_limit) {
    uint32_t cand = cand_start;
    for (; cand + 4 <= cand_limit; cand += 4) {
        uint32_t m4 = diff_mask32x4(sb_s, b_s, sb_e, b_e, cand);
        if (m4 != 0) return cand + static_cast<uint32_t>(__builtin_ctz(m4));
    }
    for (; cand < cand_limit; ++cand) {
        if (sb_e[cand] + b_e[cand] > sb_s[cand] + b_s[cand]) return cand;
    }
    return cand_limit;
}

static BYTE_WM_SIMD_INLINE void rank_all_combine_4x(const uint32_t* sb_cnt, const uint16_t* b_cnt,
                                                    const uint16_t h[4][256], bool subtract,
                                                    uint32_t out_ranks[256]) {
    for (int c = 0; c < 256; ++c) {
        uint32_t base = sb_cnt[c] + b_cnt[c];
        uint32_t tail = static_cast<uint16_t>(h[0][c] + h[1][c] + h[2][c] + h[3][c]);
        out_ranks[c] = subtract ? base - tail : base + tail;
    }
}

static BYTE_WM_SIMD_INLINE void rank_all_combine_1x(const uint32_t* sb_cnt, const uint16_t* b_cnt,
                                                    const uint16_t h[256], uint32_t sigma,
                                                    bool subtract, uint32_t out_ranks[256]) {
    for (uint32_t c = 0; c < sigma; ++c) {
        uint32_t base = sb_cnt[c] + b_cnt[c];
        uint32_t tail = static_cast<uint32_t>(h[c]);
        out_ranks[c] = subtract ? base - tail : base + tail;
    }
}

static BYTE_WM_SIMD_INLINE void scan_8buckets(const uint8_t* ptr, size_t len, size_t shift,
                                              size_t num_buckets, uint64_t* res) {
    if (len == 0 || num_buckets == 0) return;
    const __m128i mask = _mm_set1_epi8(static_cast<char>(0xFFU << shift));
    const __m128i zero = _mm_setzero_si128();
    const __m128i t0 = _mm_set1_epi8(static_cast<char>(0U << shift));
    const __m128i t1 = _mm_set1_epi8(static_cast<char>(1U << shift));
    const __m128i t2 = _mm_set1_epi8(static_cast<char>(2U << shift));
    const __m128i t3 = _mm_set1_epi8(static_cast<char>(3U << shift));
    const __m128i t4 = _mm_set1_epi8(static_cast<char>(4U << shift));
    const __m128i t5 = _mm_set1_epi8(static_cast<char>(5U << shift));
    const __m128i t6 = _mm_set1_epi8(static_cast<char>(6U << shift));
    const __m128i t7 = _mm_set1_epi8(static_cast<char>(7U << shift));

    uint64_t totals[8] = {0};
    size_t i = 0;
    while (i + 16 <= len) {
        __m128i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        __m128i a4 = zero, a5 = zero, a6 = zero, a7 = zero;
        size_t batch_end = std::min(len & ~size_t(15), i + 255 * 16);
        for (; i < batch_end; i += 16) {
            __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + i));
            __m128i b = _mm_and_si128(v, mask);
            a0 = _mm_sub_epi8(a0, _mm_cmpeq_epi8(b, t0));
            a1 = _mm_sub_epi8(a1, _mm_cmpeq_epi8(b, t1));
            a2 = _mm_sub_epi8(a2, _mm_cmpeq_epi8(b, t2));
            a3 = _mm_sub_epi8(a3, _mm_cmpeq_epi8(b, t3));
            a4 = _mm_sub_epi8(a4, _mm_cmpeq_epi8(b, t4));
            a5 = _mm_sub_epi8(a5, _mm_cmpeq_epi8(b, t5));
            a6 = _mm_sub_epi8(a6, _mm_cmpeq_epi8(b, t6));
            a7 = _mm_sub_epi8(a7, _mm_cmpeq_epi8(b, t7));
        }
        totals[0] += hsum_epi8(a0);
        totals[1] += hsum_epi8(a1);
        totals[2] += hsum_epi8(a2);
        totals[3] += hsum_epi8(a3);
        totals[4] += hsum_epi8(a4);
        totals[5] += hsum_epi8(a5);
        totals[6] += hsum_epi8(a6);
        totals[7] += hsum_epi8(a7);
    }
    if (i < len) {
        size_t rem = len - i;
        uint32_t valid_mask = (1U << rem) - 1U;
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + i));
        __m128i b = _mm_and_si128(v, mask);
        totals[0] += popcnt32(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(b, t0))) & valid_mask);
        totals[1] += popcnt32(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(b, t1))) & valid_mask);
        totals[2] += popcnt32(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(b, t2))) & valid_mask);
        totals[3] += popcnt32(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(b, t3))) & valid_mask);
        totals[4] += popcnt32(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(b, t4))) & valid_mask);
        totals[5] += popcnt32(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(b, t5))) & valid_mask);
        totals[6] += popcnt32(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(b, t6))) & valid_mask);
        totals[7] += popcnt32(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(b, t7))) & valid_mask);
    }
    const size_t limit = std::min<size_t>(8, num_buckets);
    for (size_t k = 0; k < limit; ++k) res[k] += totals[k];
}

static BYTE_WM_SIMD_INLINE void add_bucket_counts(const uint32_t* sb_s, const uint16_t* b_s,
                                                  const uint32_t* sb_e, const uint16_t* b_e,
                                                  size_t shift, size_t limit, uint64_t* res) {
    const size_t span = size_t(1) << shift;
    for (size_t p = 0; p < limit; ++p) {
        size_t c_lo = p << shift;
        size_t c_hi = std::min<size_t>(256, c_lo + span);
        uint64_t acc = 0;
        for (size_t c = c_lo; c < c_hi; ++c) {
            acc += (sb_e[c] + b_e[c]) - (sb_s[c] + b_s[c]);
        }
        res[p] += acc;
    }
}

static BYTE_WM_SIMD_INLINE void add_histogram_diff(const uint32_t* sb_s, const uint16_t* b_s,
                                                   const uint32_t* sb_e, const uint16_t* b_e,
                                                   uint32_t counts[256]) {
    for (int c = 0; c < 256; ++c) {
        counts[c] += (sb_e[c] + b_e[c]) - (sb_s[c] + b_s[c]);
    }
}

static BYTE_WM_SIMD_INLINE uint16_t soarle_find_run_small(const uint8_t* ends, uint16_t R, uint16_t off) {
    const __m128i off_v = _mm_set1_epi16(static_cast<int16_t>(off));
    for (uint16_t base = 0; base < R; base += 8) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ends + static_cast<size_t>(base) * 2));
        uint32_t m8 = static_cast<uint32_t>(
            _mm_movemask_epi8(_mm_packs_epi16(_mm_cmpgt_epi16(v, off_v), _mm_setzero_si128()))) & 0xFFU;
        if (base + 8 > R) m8 &= (1U << (R - base)) - 1U;
        if (m8) return static_cast<uint16_t>(base + __builtin_ctz(m8));
    }
    return static_cast<uint16_t>(R - 1);
}

static BYTE_WM_SIMD_INLINE uint32_t soarle_count_le32(const uint8_t* ends, const uint8_t* vals, uint16_t R,
                                                      size_t s, size_t e, uint8_t c) {
    uint32_t total = 0;
    const __m128i tgt = _mm_set1_epi8(static_cast<char>(c));
    for (size_t base = 0; base < R; base += 16) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vals + base));
        uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, tgt)));
        if (base + 16 > R) mask &= (1U << (R - base)) - 1U;
        while (mask) {
            uint32_t r = static_cast<uint32_t>(base + __builtin_ctz(mask));
            uint32_t r_start = (r == 0) ? 0U : static_cast<uint32_t>(load_u16_le(ends + (r - 1) * 2));
            uint32_t r_end = static_cast<uint32_t>(load_u16_le(ends + r * 2));
            uint32_t ov_s = std::max<uint32_t>(r_start, static_cast<uint32_t>(s));
            uint32_t ov_e = std::min<uint32_t>(r_end, static_cast<uint32_t>(e));
            if (ov_s < ov_e) total += (ov_e - ov_s);
            mask &= mask - 1;
        }
    }
    return total;
}

static BYTE_WM_SIMD_INLINE uint32_t soarle_count_mid(const uint8_t* ends, const uint8_t* vals,
                                                     size_t cur, size_t end_r, uint8_t c) {
    uint32_t total = 0;
    const __m128i tgt = _mm_set1_epi8(static_cast<char>(c));
    while (cur < end_r) {
        size_t chunk_len = std::min<size_t>(16, end_r - cur);
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vals + cur));
        uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, tgt)));
        if (chunk_len < 16) mask &= ((1U << chunk_len) - 1U);
        while (mask) {
            uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mask));
            size_t r = cur + bit;
            total += load_u16_le(ends + r * 2) - load_u16_le(ends + (r - 1) * 2);
            mask &= mask - 1;
        }
        cur += chunk_len;
    }
    return total;
}

static BYTE_WM_SIMD_INLINE size_t soarle_select_runs(const uint8_t* ends, const uint8_t* vals, uint16_t R,
                                                     uint8_t c, uint32_t rem, size_t base_pos, size_t not_found) {
    const __m128i tgt = _mm_set1_epi8(static_cast<char>(c));
    size_t cur = 0;
    while (cur < R) {
        size_t chunk_len = std::min<size_t>(16, R - cur);
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vals + cur));
        uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, tgt)));
        if (chunk_len < 16) mask &= ((1U << chunk_len) - 1U);
        while (mask) {
            uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mask));
            size_t r = cur + bit;
            uint16_t start = (r == 0) ? 0 : load_u16_le(ends + (r - 1) * 2);
            uint16_t len = static_cast<uint16_t>(load_u16_le(ends + r * 2) - start);
            if (rem < len) return base_pos + start + rem;
            rem -= len;
            mask &= mask - 1;
        }
        cur += chunk_len;
    }
    return not_found;
}

} // namespace byte_wm::detail::simd

#undef BYTE_WM_SIMD_INLINE

#endif // BYTE_WM_SIMD_SSE4_KERNELS_HPP
