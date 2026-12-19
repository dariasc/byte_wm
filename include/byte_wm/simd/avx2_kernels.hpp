/*
 * avx2_kernels.hpp
 *
 * Shared AVX2 + BMI2 SIMD kernels for byte_wm block handling.
 */

#ifndef BYTE_WM_SIMD_AVX2_KERNELS_HPP
#define BYTE_WM_SIMD_AVX2_KERNELS_HPP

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

static BYTE_WM_SIMD_INLINE uint16_t load_u16_le(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static BYTE_WM_SIMD_INLINE size_t select_in_word64(uint64_t w, uint32_t r) {
    return static_cast<size_t>(__builtin_ctzll(_pdep_u64(1ULL << r, w)));
}

static BYTE_WM_SIMD_INLINE uint32_t hsum_epi8(__m256i acc) {
    __m256i sums = _mm256_sad_epu8(acc, _mm256_setzero_si256());
    return static_cast<uint32_t>(_mm256_extract_epi64(sums, 0) + _mm256_extract_epi64(sums, 1) +
                                 _mm256_extract_epi64(sums, 2) + _mm256_extract_epi64(sums, 3));
}

static BYTE_WM_SIMD_INLINE uint32_t count_bytes(const uint8_t* ptr, size_t len, uint8_t c) {
    if (len == 0) return 0;
    const __m256i tgt = _mm256_set1_epi8(static_cast<char>(c));
    if (len <= 32) {
        __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, tgt)));
        uint32_t valid = (len == 32) ? 0xFFFFFFFFU : ((1U << len) - 1U);
        return _mm_popcnt_u32(mask & valid);
    }
    if (len <= 64) {
        __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
        __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32));
        uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, tgt)));
        uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, tgt)));
        size_t rem = len - 32;
        uint32_t valid_m1 = (rem == 32) ? 0xFFFFFFFFU : ((1U << rem) - 1U);
        return _mm_popcnt_u32(m0) + _mm_popcnt_u32(m1 & valid_m1);
    }

    uint32_t total = 0;
    size_t i = 0;
    // Flush each accumulator separately every 255 iterations to prevent uint8_t overflow.
    while (i + 64 <= len) {
        __m256i accum0 = _mm256_setzero_si256();
        __m256i accum1 = _mm256_setzero_si256();
        const size_t batch_end = std::min(len & ~size_t(63), i + 255 * 64);
        for (; i < batch_end; i += 64) {
            __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
            __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 32));
            accum0 = _mm256_sub_epi8(accum0, _mm256_cmpeq_epi8(c0, tgt));
            accum1 = _mm256_sub_epi8(accum1, _mm256_cmpeq_epi8(c1, tgt));
        }
        total += hsum_epi8(accum0) + hsum_epi8(accum1);
    }
    if (i + 32 <= len) {
        __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, tgt)));
        total += _mm_popcnt_u32(mask);
        i += 32;
    }
    if (i < len) {
        size_t rem = len - i;
        __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, tgt)));
        total += _mm_popcnt_u32(mask & ((1U << rem) - 1U));
    }
    return total;
}

static BYTE_WM_SIMD_INLINE void count_bytes_multi2(const uint8_t* ptr, size_t len,
                                                   uint8_t s0, uint8_t s1, uint32_t& o0, uint32_t& o1) {
    if (len == 0) {
        o0 = o1 = 0;
        return;
    }
    const __m256i t0 = _mm256_set1_epi8(static_cast<char>(s0));
    const __m256i t1 = _mm256_set1_epi8(static_cast<char>(s1));

    if (len <= 32) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
        uint32_t valid = (len == 32) ? 0xFFFFFFFFU : ((1U << len) - 1U);
        o0 = _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t0))) & valid);
        o1 = _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t1))) & valid);
        return;
    }

    uint32_t tot0 = 0, tot1 = 0;
    size_t i = 0;
    while (i + 64 <= len) {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i b0 = _mm256_setzero_si256();
        __m256i b1 = _mm256_setzero_si256();
        const size_t batch_end = std::min(len & ~size_t(63), i + 255 * 64);
        for (; i < batch_end; i += 64) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 32));
            a0 = _mm256_sub_epi8(a0, _mm256_cmpeq_epi8(v0, t0));
            b0 = _mm256_sub_epi8(b0, _mm256_cmpeq_epi8(v1, t0));
            a1 = _mm256_sub_epi8(a1, _mm256_cmpeq_epi8(v0, t1));
            b1 = _mm256_sub_epi8(b1, _mm256_cmpeq_epi8(v1, t1));
        }
        tot0 += hsum_epi8(a0) + hsum_epi8(b0);
        tot1 += hsum_epi8(a1) + hsum_epi8(b1);
    }
    if (i + 32 <= len) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        tot0 += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, t0))));
        tot1 += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, t1))));
        i += 32;
    }
    if (i < len) {
        uint32_t valid = (1U << (len - i)) - 1U;
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        tot0 += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t0))) & valid);
        tot1 += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t1))) & valid);
    }
    o0 = tot0;
    o1 = tot1;
}

static BYTE_WM_SIMD_INLINE void count_bytes_multi4(const uint8_t* ptr, size_t len,
                                                   const uint8_t syms[4], uint32_t out[4]) {
    if (len == 0) {
        out[0] = out[1] = out[2] = out[3] = 0;
        return;
    }
    const __m256i t0 = _mm256_set1_epi8(static_cast<char>(syms[0]));
    const __m256i t1 = _mm256_set1_epi8(static_cast<char>(syms[1]));
    const __m256i t2 = _mm256_set1_epi8(static_cast<char>(syms[2]));
    const __m256i t3 = _mm256_set1_epi8(static_cast<char>(syms[3]));

    if (len <= 32) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
        uint32_t valid = (len == 32) ? 0xFFFFFFFFU : ((1U << len) - 1U);
        out[0] = _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t0))) & valid);
        out[1] = _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t1))) & valid);
        out[2] = _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t2))) & valid);
        out[3] = _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t3))) & valid);
        return;
    }

    uint32_t tot0 = 0, tot1 = 0, tot2 = 0, tot3 = 0;
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        const size_t batch_end = std::min(len & ~size_t(31), i + 255 * 32);
        for (; i < batch_end; i += 32) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
            a0 = _mm256_sub_epi8(a0, _mm256_cmpeq_epi8(v, t0));
            a1 = _mm256_sub_epi8(a1, _mm256_cmpeq_epi8(v, t1));
            a2 = _mm256_sub_epi8(a2, _mm256_cmpeq_epi8(v, t2));
            a3 = _mm256_sub_epi8(a3, _mm256_cmpeq_epi8(v, t3));
        }
        tot0 += hsum_epi8(a0);
        tot1 += hsum_epi8(a1);
        tot2 += hsum_epi8(a2);
        tot3 += hsum_epi8(a3);
    }
    if (i < len) {
        uint32_t valid = (1U << (len - i)) - 1U;
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        tot0 += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t0))) & valid);
        tot1 += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t1))) & valid);
        tot2 += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t2))) & valid);
        tot3 += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t3))) & valid);
    }
    out[0] = tot0;
    out[1] = tot1;
    out[2] = tot2;
    out[3] = tot3;
}

static BYTE_WM_SIMD_INLINE size_t select_bytes(const uint8_t* ptr, size_t len, uint8_t c, uint32_t rem) {
    size_t pos = 0;
    __m256i tgt = _mm256_set1_epi8(static_cast<char>(c));
    while (pos + 32 <= len) {
        __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + pos));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, tgt)));
        uint32_t pop = _mm_popcnt_u32(mask);
        if (rem < pop) {
            return pos + __builtin_ctz(_pdep_u32(1U << rem, mask));
        }
        rem -= pop;
        pos += 32;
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
    const __m256i tgt = _mm256_set1_epi8(static_cast<char>(c));
    size_t end = len;
    while (end >= 32) {
        end -= 32;
        __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + end));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, tgt)));
        uint32_t pop = _mm_popcnt_u32(mask);
        if (rev_rem < pop) {
            return end + __builtin_ctz(_pdep_u32(1U << (pop - 1 - rev_rem), mask));
        }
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

static BYTE_WM_SIMD_INLINE __m256i filter_ge_u8(__m256i chunk, __m256i tgt, __m256i all_ff) {
    __m256i ge = _mm256_cmpeq_epi8(_mm256_max_epu8(chunk, tgt), chunk);
    return _mm256_blendv_epi8(all_ff, chunk, ge);
}

static BYTE_WM_SIMD_INLINE uint32_t finish_min_ge(__m256i min_acc, const uint8_t* ptr, size_t len) {
    __m128i m128 = _mm_min_epu8(_mm256_castsi256_si128(min_acc), _mm256_extracti128_si256(min_acc, 1));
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
    const __m256i tgt = _mm256_set1_epi8(static_cast<char>(min_target));
    const __m256i all_ff = _mm256_set1_epi8(static_cast<char>(0xFF));

    if (len < 32) {
        const __m256i indices = _mm256_setr_epi8(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31);
        __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
        __m256i in_range = _mm256_cmpgt_epi8(_mm256_set1_epi8(static_cast<char>(len)), indices);
        __m256i eq_tgt = _mm256_and_si256(in_range, _mm256_cmpeq_epi8(chunk, tgt));
        if (!_mm256_testz_si256(eq_tgt, eq_tgt)) return min_target;
        __m256i ge = _mm256_cmpeq_epi8(_mm256_max_epu8(chunk, tgt), chunk);
        return finish_min_ge(_mm256_blendv_epi8(all_ff, chunk, _mm256_and_si256(in_range, ge)), ptr, len);
    }

    if (len <= 512) {
        __m256i acc0 = all_ff, acc1 = all_ff, acc2 = all_ff, acc3 = all_ff;
        size_t i = 0;
        for (; i + 128 <= len; i += 128) {
            acc0 = _mm256_min_epu8(acc0, filter_ge_u8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i)), tgt, all_ff));
            acc1 = _mm256_min_epu8(acc1, filter_ge_u8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 32)), tgt, all_ff));
            acc2 = _mm256_min_epu8(acc2, filter_ge_u8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 64)), tgt, all_ff));
            acc3 = _mm256_min_epu8(acc3, filter_ge_u8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 96)), tgt, all_ff));
        }
        for (; i + 32 <= len; i += 32) {
            acc0 = _mm256_min_epu8(acc0, filter_ge_u8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i)), tgt, all_ff));
        }
        __m256i min_acc = _mm256_min_epu8(_mm256_min_epu8(acc0, acc1), _mm256_min_epu8(acc2, acc3));
        if (i < len) {
            min_acc = _mm256_min_epu8(min_acc, filter_ge_u8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + len - 32)), tgt, all_ff));
        }
        return finish_min_ge(min_acc, ptr, len);
    }

    __m256i acc0 = all_ff, acc1 = all_ff;
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 32));
        __m256i eq_tgt = _mm256_or_si256(_mm256_cmpeq_epi8(c0, tgt), _mm256_cmpeq_epi8(c1, tgt));
        if (!_mm256_testz_si256(eq_tgt, eq_tgt)) return min_target;
        acc0 = _mm256_min_epu8(acc0, filter_ge_u8(c0, tgt, all_ff));
        acc1 = _mm256_min_epu8(acc1, filter_ge_u8(c1, tgt, all_ff));
    }
    if (i + 32 <= len) {
        __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        __m256i eq_tgt = _mm256_cmpeq_epi8(c0, tgt);
        if (!_mm256_testz_si256(eq_tgt, eq_tgt)) return min_target;
        acc0 = _mm256_min_epu8(acc0, filter_ge_u8(c0, tgt, all_ff));
        i += 32;
    }
    __m256i min_acc = _mm256_min_epu8(acc0, acc1);
    if (i < len) {
        __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + len - 32));
        __m256i eq_tgt = _mm256_cmpeq_epi8(c, tgt);
        if (!_mm256_testz_si256(eq_tgt, eq_tgt)) return min_target;
        min_acc = _mm256_min_epu8(min_acc, filter_ge_u8(c, tgt, all_ff));
    }
    return finish_min_ge(min_acc, ptr, len);
}

static BYTE_WM_SIMD_INLINE bool exists_byte_slice(const uint8_t* ptr, size_t len, uint8_t target) {
    if (len == 0) return false;
    const __m256i tgt = _mm256_set1_epi8(static_cast<char>(target));
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i + 32));
        __m256i eq = _mm256_or_si256(_mm256_cmpeq_epi8(c0, tgt), _mm256_cmpeq_epi8(c1, tgt));
        if (!_mm256_testz_si256(eq, eq)) return true;
    }
    if (i + 32 <= len) {
        __m256i eq = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i)), tgt);
        if (!_mm256_testz_si256(eq, eq)) return true;
        i += 32;
    }
    if (i < len) {
        size_t rem = len - i;
        uint32_t mask = static_cast<uint32_t>(
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i)), tgt)));
        if (mask & ((1U << rem) - 1U)) return true;
    }
    return false;
}

static BYTE_WM_SIMD_INLINE uint32_t exists_multi_slice(const uint8_t* ptr, size_t len,
                                                       const uint8_t* syms, int cnt, uint32_t found_mask) {
    const uint32_t all_found = (1U << cnt) - 1U;
    if (len == 0 || found_mask == all_found) return found_mask;
    if (cnt == 1) return exists_byte_slice(ptr, len, syms[0]) ? 1U : 0U;

    const __m256i t0 = _mm256_set1_epi8(static_cast<char>(syms[0]));
    const __m256i t1 = _mm256_set1_epi8(static_cast<char>(syms[1]));
    const __m256i t2 = _mm256_set1_epi8(static_cast<char>(cnt > 2 ? syms[2] : syms[0]));
    const __m256i t3 = _mm256_set1_epi8(static_cast<char>(cnt > 3 ? syms[3] : syms[0]));

    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();

    size_t i = 0;
    while (i + 32 <= len) {
        const size_t chunk_end = std::min(len & ~size_t(31), i + 256);
        for (; i < chunk_end; i += 32) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
            acc0 = _mm256_or_si256(acc0, _mm256_cmpeq_epi8(v, t0));
            acc1 = _mm256_or_si256(acc1, _mm256_cmpeq_epi8(v, t1));
            if (cnt > 2) acc2 = _mm256_or_si256(acc2, _mm256_cmpeq_epi8(v, t2));
            if (cnt > 3) acc3 = _mm256_or_si256(acc3, _mm256_cmpeq_epi8(v, t3));
        }
        if (!_mm256_testz_si256(acc0, acc0)) found_mask |= 1U;
        if (!_mm256_testz_si256(acc1, acc1)) found_mask |= 2U;
        if (cnt > 2 && !_mm256_testz_si256(acc2, acc2)) found_mask |= 4U;
        if (cnt > 3 && !_mm256_testz_si256(acc3, acc3)) found_mask |= 8U;
        if (found_mask == all_found) return found_mask;
    }
    if (i < len) {
        const uint32_t valid = (1U << (len - i)) - 1U;
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        if (!(found_mask & 1U) && (static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t0))) & valid)) found_mask |= 1U;
        if (!(found_mask & 2U) && (static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t1))) & valid)) found_mask |= 2U;
        if (cnt > 2 && !(found_mask & 4U) && (static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t2))) & valid)) found_mask |= 4U;
        if (cnt > 3 && !(found_mask & 8U) && (static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, t3))) & valid)) found_mask |= 8U;
    }
    return found_mask;
}

static BYTE_WM_SIMD_INLINE void pack_seen_mask(const uint8_t seen[256], uint64_t present[4]) {
    const __m256i zero = _mm256_setzero_si256();
    for (int w = 0; w < 4; ++w) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(seen + w * 64));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(seen + w * 64 + 32));
        uint32_t m0 = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, zero)));
        uint32_t m1 = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, zero)));
        present[w] = static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32);
    }
}

static BYTE_WM_SIMD_INLINE void pack_seen_mask_or(const uint8_t seen[256], uint64_t present[4]) {
    const __m256i zero = _mm256_setzero_si256();
    for (int w = 0; w < 4; ++w) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(seen + w * 64));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(seen + w * 64 + 32));
        uint32_t m0 = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, zero)));
        uint32_t m1 = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, zero)));
        present[w] |= static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32);
    }
}

static BYTE_WM_SIMD_INLINE bool intersect_mask256(uint64_t common[4], const uint64_t other[4]) {
    __m256i vc = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(common)),
                                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(other)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(common), vc);
    return !_mm256_testz_si256(vc, vc);
}

static BYTE_WM_SIMD_INLINE bool compute_missing_mask256(const uint64_t common[4], const uint64_t block_present[4],
                                                        uint64_t miss_arr[4]) {
    __m256i vc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(common));
    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block_present));
    __m256i missing = _mm256_andnot_si256(vb, vc);
    if (_mm256_testz_si256(missing, missing)) return true;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(miss_arr), missing);
    return false;
}

static BYTE_WM_SIMD_INLINE void collect_diff_mask16(const uint16_t* b_s, const uint16_t* b_e,
                                                    uint32_t sigma, uint64_t out[4],
                                                    const uint64_t* filter = nullptr) {
    for (uint32_t c = 0; c < sigma; c += 16) {
        if (filter && filter[c >> 6] == 0) continue;
        __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_s + c));
        __m256i ve = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_e + c));
        uint32_t m32 = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi16(vs, ve)));
        uint64_t m16 = static_cast<uint64_t>(_pext_u32(m32, 0x55555555U));
        out[c >> 6] |= (m16 << (c & 63));
    }
}

static BYTE_WM_SIMD_INLINE void collect_diff_mask32(const uint32_t* sb_s, const uint16_t* b_s,
                                                    const uint32_t* sb_e, const uint16_t* b_e,
                                                    uint32_t sigma, uint64_t out[4],
                                                    const uint64_t* filter = nullptr) {
    for (uint32_t c = 0; c < sigma; c += 8) {
        if (filter && filter[c >> 6] == 0) continue;
        __m256i cs = _mm256_add_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb_s + c)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_s + c))));
        __m256i ce = _mm256_add_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb_e + c)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_e + c))));
        __m256i eq = _mm256_cmpeq_epi32(cs, ce);
        uint64_t m8 = (~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(eq)))) & 0xFFU;
        out[c >> 6] |= (m8 << (c & 63));
    }
}

static BYTE_WM_SIMD_INLINE uint32_t find_first_diff16(const uint16_t* b_s, const uint16_t* b_e,
                                                      uint32_t cand_start, uint32_t cand_limit) {
    uint32_t cand = cand_start;
    for (; cand + 16 <= cand_limit; cand += 16) {
        __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_s + cand));
        __m256i ve = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_e + cand));
        uint32_t m32 = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi16(vs, ve)));
        uint32_t m16 = _pext_u32(m32, 0x55555555U);
        if (m16 != 0) return cand + static_cast<uint32_t>(__builtin_ctz(m16));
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
    for (; cand + 8 <= cand_limit; cand += 8) {
        __m256i cs = _mm256_add_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb_s + cand)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_s + cand))));
        __m256i ce = _mm256_add_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb_e + cand)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_e + cand))));
        __m256i eq = _mm256_cmpeq_epi32(cs, ce);
        uint32_t m8 = (~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(eq)))) & 0xFFU;
        if (m8 != 0) return cand + static_cast<uint32_t>(__builtin_ctz(m8));
    }
    for (; cand < cand_limit; ++cand) {
        if (sb_e[cand] + b_e[cand] > sb_s[cand] + b_s[cand]) return cand;
    }
    return cand_limit;
}

static BYTE_WM_SIMD_INLINE void rank_all_combine_4x(const uint32_t* sb_cnt, const uint16_t* b_cnt,
                                                    const uint16_t h[4][256], bool subtract,
                                                    uint32_t out_ranks[256]) {
    for (int c = 0; c < 256; c += 8) {
        __m256i base = _mm256_add_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb_cnt + c)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_cnt + c))));
        __m128i s01 = _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(h[0] + c)),
                                    _mm_load_si128(reinterpret_cast<const __m128i*>(h[1] + c)));
        __m128i s23 = _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(h[2] + c)),
                                    _mm_load_si128(reinterpret_cast<const __m128i*>(h[3] + c)));
        __m256i tail32 = _mm256_cvtepu16_epi32(_mm_add_epi16(s01, s23));
        __m256i res = subtract ? _mm256_sub_epi32(base, tail32) : _mm256_add_epi32(base, tail32);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_ranks + c), res);
    }
}

static BYTE_WM_SIMD_INLINE void rank_all_combine_1x(const uint32_t* sb_cnt, const uint16_t* b_cnt,
                                                    const uint16_t h[256], uint32_t sigma,
                                                    bool subtract, uint32_t out_ranks[256]) {
    for (uint32_t c = 0; c < sigma; c += 8) {
        __m256i base = _mm256_add_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb_cnt + c)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_cnt + c))));
        __m256i tail32 = _mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(h + c)));
        __m256i res = subtract ? _mm256_sub_epi32(base, tail32) : _mm256_add_epi32(base, tail32);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_ranks + c), res);
    }
}

static BYTE_WM_SIMD_INLINE void scan_8buckets(const uint8_t* ptr, size_t len, size_t shift,
                                              size_t num_buckets, uint64_t* res) {
    if (len == 0 || num_buckets == 0) return;
    const __m256i mask = _mm256_set1_epi8(static_cast<char>(0xFFU << shift));
    const __m256i zero = _mm256_setzero_si256();
    const __m256i t0 = _mm256_set1_epi8(static_cast<char>(0U << shift));
    const __m256i t1 = _mm256_set1_epi8(static_cast<char>(1U << shift));
    const __m256i t2 = _mm256_set1_epi8(static_cast<char>(2U << shift));
    const __m256i t3 = _mm256_set1_epi8(static_cast<char>(3U << shift));
    const __m256i t4 = _mm256_set1_epi8(static_cast<char>(4U << shift));
    const __m256i t5 = _mm256_set1_epi8(static_cast<char>(5U << shift));
    const __m256i t6 = _mm256_set1_epi8(static_cast<char>(6U << shift));
    const __m256i t7 = _mm256_set1_epi8(static_cast<char>(7U << shift));

    uint64_t totals[8] = {0};
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        __m256i a4 = zero, a5 = zero, a6 = zero, a7 = zero;
        size_t batch_end = std::min(len & ~size_t(31), i + 255 * 32);
        for (; i < batch_end; i += 32) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
            __m256i b = _mm256_and_si256(v, mask);
            a0 = _mm256_sub_epi8(a0, _mm256_cmpeq_epi8(b, t0));
            a1 = _mm256_sub_epi8(a1, _mm256_cmpeq_epi8(b, t1));
            a2 = _mm256_sub_epi8(a2, _mm256_cmpeq_epi8(b, t2));
            a3 = _mm256_sub_epi8(a3, _mm256_cmpeq_epi8(b, t3));
            a4 = _mm256_sub_epi8(a4, _mm256_cmpeq_epi8(b, t4));
            a5 = _mm256_sub_epi8(a5, _mm256_cmpeq_epi8(b, t5));
            a6 = _mm256_sub_epi8(a6, _mm256_cmpeq_epi8(b, t6));
            a7 = _mm256_sub_epi8(a7, _mm256_cmpeq_epi8(b, t7));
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
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        __m256i b = _mm256_and_si256(v, mask);
        totals[0] += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(b, t0))) & valid_mask);
        totals[1] += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(b, t1))) & valid_mask);
        totals[2] += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(b, t2))) & valid_mask);
        totals[3] += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(b, t3))) & valid_mask);
        totals[4] += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(b, t4))) & valid_mask);
        totals[5] += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(b, t5))) & valid_mask);
        totals[6] += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(b, t6))) & valid_mask);
        totals[7] += _mm_popcnt_u32(static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(b, t7))) & valid_mask);
    }
    const size_t limit = std::min<size_t>(8, num_buckets);
    for (size_t k = 0; k < limit; ++k) res[k] += totals[k];
}

static BYTE_WM_SIMD_INLINE void add_bucket_counts(const uint32_t* sb_s, const uint16_t* b_s,
                                                  const uint32_t* sb_e, const uint16_t* b_e,
                                                  size_t shift, size_t limit, uint64_t* res) {
    auto hsum32 = [](const __m256i& v) -> uint64_t {
        __m128i lo = _mm256_castsi256_si128(v);
        __m128i hi = _mm256_extracti128_si256(v, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        __m128i s64 = _mm_add_epi64(_mm_cvtepu32_epi64(s), _mm_cvtepu32_epi64(_mm_srli_si128(s, 8)));
        return static_cast<uint64_t>(_mm_extract_epi64(s64, 0)) +
               static_cast<uint64_t>(_mm_extract_epi64(s64, 1));
    };
    const size_t span = size_t(1) << shift;
    for (size_t p = 0; p < limit; ++p) {
        size_t c_lo = p << shift;
        size_t c_hi = std::min<size_t>(256, c_lo + span);
        uint64_t acc = 0;
        size_t c = c_lo;
        if (c_lo + 8 <= c_hi) {
            __m256i vsum = _mm256_setzero_si256();
            for (; c + 8 <= c_hi; c += 8) {
                __m256i cs = _mm256_add_epi32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb_s + c)),
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_s + c))));
                __m256i ce = _mm256_add_epi32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb_e + c)),
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_e + c))));
                vsum = _mm256_add_epi32(vsum, _mm256_sub_epi32(ce, cs));
            }
            acc = hsum32(vsum);
        }
        for (; c < c_hi; ++c) {
            acc += (sb_e[c] + b_e[c]) - (sb_s[c] + b_s[c]);
        }
        res[p] += acc;
    }
}

static BYTE_WM_SIMD_INLINE void add_histogram_diff(const uint32_t* sb_s, const uint16_t* b_s,
                                                   const uint32_t* sb_e, const uint16_t* b_e,
                                                   uint32_t counts[256]) {
    for (int c = 0; c < 256; c += 8) {
        __m256i cs = _mm256_add_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb_s + c)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_s + c))));
        __m256i ce = _mm256_add_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb_e + c)),
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_e + c))));
        __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(counts + c));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(counts + c),
                            _mm256_add_epi32(cur, _mm256_sub_epi32(ce, cs)));
    }
}

static BYTE_WM_SIMD_INLINE uint16_t soarle_find_run_small(const uint8_t* ends, uint16_t R, uint16_t off) {
    const __m256i off_v = _mm256_set1_epi16(static_cast<int16_t>(off));
    for (uint16_t base = 0; base < R; base += 16) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ends + static_cast<size_t>(base) * 2));
        uint32_t m32 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi16(v, off_v)));
        uint32_t m16 = _pext_u32(m32, 0x55555555U);
        if (base + 16 > R) m16 &= (1U << (R - base)) - 1U;
        if (m16) return static_cast<uint16_t>(base + __builtin_ctz(m16));
    }
    return static_cast<uint16_t>(R - 1);
}

static BYTE_WM_SIMD_INLINE uint32_t soarle_count_le32(const uint8_t* ends, const uint8_t* vals, uint16_t R,
                                                      size_t s, size_t e, uint8_t c) {
    uint32_t total = 0;
    const __m256i tgt = _mm256_set1_epi8(static_cast<char>(c));
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vals));
    uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, tgt)));
    if (R < 32) mask &= (1U << R) - 1U;
    while (mask) {
        uint32_t r = static_cast<uint32_t>(__builtin_ctz(mask));
        uint32_t r_start = (r == 0) ? 0U : static_cast<uint32_t>(load_u16_le(ends + (r - 1) * 2));
        uint32_t r_end = static_cast<uint32_t>(load_u16_le(ends + r * 2));
        uint32_t ov_s = std::max<uint32_t>(r_start, static_cast<uint32_t>(s));
        uint32_t ov_e = std::min<uint32_t>(r_end, static_cast<uint32_t>(e));
        if (ov_s < ov_e) total += (ov_e - ov_s);
        mask &= mask - 1;
    }
    return total;
}

static BYTE_WM_SIMD_INLINE uint32_t soarle_count_mid(const uint8_t* ends, const uint8_t* vals,
                                                     size_t cur, size_t end_r, uint8_t c) {
    uint32_t total = 0;
    const __m256i tgt = _mm256_set1_epi8(static_cast<char>(c));
    while (cur < end_r) {
        size_t chunk_len = std::min<size_t>(32, end_r - cur);
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vals + cur));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, tgt)));
        if (chunk_len < 32) mask &= ((1U << chunk_len) - 1U);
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
    const __m256i tgt = _mm256_set1_epi8(static_cast<char>(c));
    size_t cur = 0;
    while (cur < R) {
        size_t chunk_len = std::min<size_t>(32, R - cur);
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vals + cur));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, tgt)));
        if (chunk_len < 32) mask &= ((1U << chunk_len) - 1U);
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

#endif // BYTE_WM_SIMD_AVX2_KERNELS_HPP
