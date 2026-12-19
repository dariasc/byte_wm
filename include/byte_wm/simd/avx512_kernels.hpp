/*
 * avx512_kernels.hpp
 *
 * Shared AVX-512 (F/BW/VL/DQ) + BMI2 SIMD kernels for byte_wm block handling.
 */

#ifndef BYTE_WM_SIMD_AVX512_KERNELS_HPP
#define BYTE_WM_SIMD_AVX512_KERNELS_HPP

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

static BYTE_WM_SIMD_INLINE __mmask64 tail_mask64(size_t rem) {
    return (rem >= 64) ? ~__mmask64(0) : ((__mmask64(1) << rem) - __mmask64(1));
}

static BYTE_WM_SIMD_INLINE uint32_t hsum_epi8(__m512i acc) {
    __m512i sums = _mm512_sad_epu8(acc, _mm512_setzero_si512());
    return static_cast<uint32_t>(_mm512_reduce_add_epi64(sums));
}

static BYTE_WM_SIMD_INLINE uint32_t count_bytes(const uint8_t* ptr, size_t len, uint8_t c) {
    if (len == 0) return 0;
    const __m512i tgt = _mm512_set1_epi8(static_cast<char>(c));
    if (len <= 64) {
        __mmask64 valid = tail_mask64(len);
        __m512i c0 = _mm512_maskz_loadu_epi8(valid, ptr);
        return static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, c0, tgt)));
    }
    if (len <= 128) {
        __m512i c0 = _mm512_loadu_si512(ptr);
        __mmask64 valid1 = tail_mask64(len - 64);
        __m512i c1 = _mm512_maskz_loadu_epi8(valid1, ptr + 64);
        return static_cast<uint32_t>(_mm_popcnt_u64(_mm512_cmpeq_epi8_mask(c0, tgt)) +
                                     _mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid1, c1, tgt)));
    }

    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i zero = _mm512_setzero_si512();
    uint32_t total = 0;
    size_t i = 0;
    // Pure-ZMM byte accumulators (zero per-iteration kmov/popcnt), flushed every 255 iterations.
    while (i + 128 <= len) {
        __m512i accum0 = zero;
        __m512i accum1 = zero;
        const size_t batch_end = std::min(len & ~size_t(127), i + 255 * 128);
        for (; i < batch_end; i += 128) {
            __mmask64 m0 = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr + i), tgt);
            __mmask64 m1 = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr + i + 64), tgt);
            accum0 = _mm512_mask_add_epi8(accum0, m0, accum0, ones);
            accum1 = _mm512_mask_add_epi8(accum1, m1, accum1, ones);
        }
        total += hsum_epi8(accum0) + hsum_epi8(accum1);
    }
    if (i + 64 <= len) {
        total += static_cast<uint32_t>(_mm_popcnt_u64(_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr + i), tgt)));
        i += 64;
    }
    if (i < len) {
        __mmask64 valid = tail_mask64(len - i);
        __m512i c0 = _mm512_maskz_loadu_epi8(valid, ptr + i);
        total += static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, c0, tgt)));
    }
    return total;
}

static BYTE_WM_SIMD_INLINE void count_bytes_multi2(const uint8_t* ptr, size_t len,
                                                   uint8_t s0, uint8_t s1, uint32_t& o0, uint32_t& o1) {
    if (len == 0) {
        o0 = o1 = 0;
        return;
    }
    const __m512i t0 = _mm512_set1_epi8(static_cast<char>(s0));
    const __m512i t1 = _mm512_set1_epi8(static_cast<char>(s1));
    if (len <= 64) {
        __mmask64 valid = tail_mask64(len);
        __m512i v = _mm512_maskz_loadu_epi8(valid, ptr);
        o0 = static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, v, t0)));
        o1 = static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, v, t1)));
        return;
    }
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i zero = _mm512_setzero_si512();
    uint32_t tot0 = 0, tot1 = 0;
    size_t i = 0;
    while (i + 128 <= len) {
        __m512i a0 = zero, a1 = zero, b0 = zero, b1 = zero;
        const size_t batch_end = std::min(len & ~size_t(127), i + 255 * 128);
        for (; i < batch_end; i += 128) {
            __m512i v0 = _mm512_loadu_si512(ptr + i);
            __m512i v1 = _mm512_loadu_si512(ptr + i + 64);
            a0 = _mm512_mask_add_epi8(a0, _mm512_cmpeq_epi8_mask(v0, t0), a0, ones);
            b0 = _mm512_mask_add_epi8(b0, _mm512_cmpeq_epi8_mask(v1, t0), b0, ones);
            a1 = _mm512_mask_add_epi8(a1, _mm512_cmpeq_epi8_mask(v0, t1), a1, ones);
            b1 = _mm512_mask_add_epi8(b1, _mm512_cmpeq_epi8_mask(v1, t1), b1, ones);
        }
        tot0 += hsum_epi8(a0) + hsum_epi8(b0);
        tot1 += hsum_epi8(a1) + hsum_epi8(b1);
    }
    if (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512(ptr + i);
        tot0 += static_cast<uint32_t>(_mm_popcnt_u64(_mm512_cmpeq_epi8_mask(v, t0)));
        tot1 += static_cast<uint32_t>(_mm_popcnt_u64(_mm512_cmpeq_epi8_mask(v, t1)));
        i += 64;
    }
    if (i < len) {
        __mmask64 valid = tail_mask64(len - i);
        __m512i v = _mm512_maskz_loadu_epi8(valid, ptr + i);
        tot0 += static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, v, t0)));
        tot1 += static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, v, t1)));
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
    const __m512i t0 = _mm512_set1_epi8(static_cast<char>(syms[0]));
    const __m512i t1 = _mm512_set1_epi8(static_cast<char>(syms[1]));
    const __m512i t2 = _mm512_set1_epi8(static_cast<char>(syms[2]));
    const __m512i t3 = _mm512_set1_epi8(static_cast<char>(syms[3]));
    if (len <= 64) {
        __mmask64 valid = tail_mask64(len);
        __m512i v = _mm512_maskz_loadu_epi8(valid, ptr);
        out[0] = static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, v, t0)));
        out[1] = static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, v, t1)));
        out[2] = static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, v, t2)));
        out[3] = static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, v, t3)));
        return;
    }
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i zero = _mm512_setzero_si512();
    uint32_t tot0 = 0, tot1 = 0, tot2 = 0, tot3 = 0;
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        const size_t batch_end = std::min(len & ~size_t(63), i + 255 * 64);
        for (; i < batch_end; i += 64) {
            __m512i v = _mm512_loadu_si512(ptr + i);
            a0 = _mm512_mask_add_epi8(a0, _mm512_cmpeq_epi8_mask(v, t0), a0, ones);
            a1 = _mm512_mask_add_epi8(a1, _mm512_cmpeq_epi8_mask(v, t1), a1, ones);
            a2 = _mm512_mask_add_epi8(a2, _mm512_cmpeq_epi8_mask(v, t2), a2, ones);
            a3 = _mm512_mask_add_epi8(a3, _mm512_cmpeq_epi8_mask(v, t3), a3, ones);
        }
        tot0 += hsum_epi8(a0);
        tot1 += hsum_epi8(a1);
        tot2 += hsum_epi8(a2);
        tot3 += hsum_epi8(a3);
    }
    if (i < len) {
        __mmask64 valid = tail_mask64(len - i);
        __m512i v = _mm512_maskz_loadu_epi8(valid, ptr + i);
        tot0 += static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, v, t0)));
        tot1 += static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, v, t1)));
        tot2 += static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, v, t2)));
        tot3 += static_cast<uint32_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, v, t3)));
    }
    out[0] = tot0;
    out[1] = tot1;
    out[2] = tot2;
    out[3] = tot3;
}

static BYTE_WM_SIMD_INLINE size_t select_bytes(const uint8_t* ptr, size_t len, uint8_t c, uint32_t rem) {
    const __m512i tgt = _mm512_set1_epi8(static_cast<char>(c));
    size_t pos = 0;
    while (pos + 64 <= len) {
        __mmask64 mask = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr + pos), tgt);
        uint32_t pop = static_cast<uint32_t>(_mm_popcnt_u64(mask));
        if (rem < pop) {
            return pos + select_in_word64(mask, rem);
        }
        rem -= pop;
        pos += 64;
    }
    if (pos < len) {
        __mmask64 valid = tail_mask64(len - pos);
        __m512i v = _mm512_maskz_loadu_epi8(valid, ptr + pos);
        __mmask64 mask = _mm512_mask_cmpeq_epi8_mask(valid, v, tgt);
        uint32_t pop = static_cast<uint32_t>(_mm_popcnt_u64(mask));
        if (rem < pop) {
            return pos + select_in_word64(mask, rem);
        }
    }
    return len;
}

static BYTE_WM_SIMD_INLINE size_t select_bytes_backward(const uint8_t* ptr, size_t len, uint8_t c, uint32_t rev_rem) {
    const __m512i tgt = _mm512_set1_epi8(static_cast<char>(c));
    size_t end = len;
    while (end >= 64) {
        end -= 64;
        __mmask64 mask = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr + end), tgt);
        uint32_t pop = static_cast<uint32_t>(_mm_popcnt_u64(mask));
        if (rev_rem < pop) {
            return end + select_in_word64(mask, pop - 1 - rev_rem);
        }
        rev_rem -= pop;
    }
    if (end > 0) {
        __mmask64 valid = tail_mask64(end);
        __m512i v = _mm512_maskz_loadu_epi8(valid, ptr);
        __mmask64 mask = _mm512_mask_cmpeq_epi8_mask(valid, v, tgt);
        uint32_t pop = static_cast<uint32_t>(_mm_popcnt_u64(mask));
        if (rev_rem < pop) {
            return select_in_word64(mask, pop - 1 - rev_rem);
        }
    }
    return len;
}

static BYTE_WM_SIMD_INLINE uint32_t finish_min_ge(__m512i min_acc, bool found_255) {
    __m256i m256 = _mm256_min_epu8(_mm512_castsi512_si256(min_acc), _mm512_extracti64x4_epi64(min_acc, 1));
    __m128i m128 = _mm_min_epu8(_mm256_castsi256_si128(m256), _mm256_extracti128_si256(m256, 1));
    m128 = _mm_min_epu8(m128, _mm_srli_si128(m128, 8));
    m128 = _mm_min_epu8(m128, _mm_srli_si128(m128, 4));
    m128 = _mm_min_epu8(m128, _mm_srli_si128(m128, 2));
    m128 = _mm_min_epu8(m128, _mm_srli_si128(m128, 1));
    uint8_t mb = static_cast<uint8_t>(_mm_extract_epi8(m128, 0));
    if (mb < 255) return mb;
    return found_255 ? 255U : 256U;
}

static BYTE_WM_SIMD_INLINE uint32_t raw_min_ge(const uint8_t* ptr, size_t len, uint8_t min_target) {
    if (len == 0) return 256;
    const __m512i tgt = _mm512_set1_epi8(static_cast<char>(min_target));
    const __m512i all_ff = _mm512_set1_epi8(static_cast<char>(0xFF));

    if (len < 64) {
        __mmask64 valid = tail_mask64(len);
        __m512i chunk = _mm512_maskz_loadu_epi8(valid, ptr);
        if (_mm512_mask_cmpeq_epi8_mask(valid, chunk, tgt) != 0) return min_target;
        __mmask64 ge = _mm512_mask_cmpge_epu8_mask(valid, chunk, tgt);
        if (ge == 0) return 256;
        __m512i filtered = _mm512_mask_mov_epi8(all_ff, ge, chunk);
        return finish_min_ge(filtered, true);
    }

    __m512i acc = all_ff;
    __mmask64 any_ge = 0;
    size_t i = 0;
    for (; i + 128 <= len; i += 128) {
        __m512i c0 = _mm512_loadu_si512(ptr + i);
        __m512i c1 = _mm512_loadu_si512(ptr + i + 64);
        if ((_mm512_cmpeq_epi8_mask(c0, tgt) | _mm512_cmpeq_epi8_mask(c1, tgt)) != 0) return min_target;
        __mmask64 g0 = _mm512_cmpge_epu8_mask(c0, tgt);
        __mmask64 g1 = _mm512_cmpge_epu8_mask(c1, tgt);
        any_ge |= g0 | g1;
        acc = _mm512_mask_min_epu8(acc, g0, acc, c0);
        acc = _mm512_mask_min_epu8(acc, g1, acc, c1);
    }
    if (i + 64 <= len) {
        __m512i c0 = _mm512_loadu_si512(ptr + i);
        if (_mm512_cmpeq_epi8_mask(c0, tgt) != 0) return min_target;
        __mmask64 g0 = _mm512_cmpge_epu8_mask(c0, tgt);
        any_ge |= g0;
        acc = _mm512_mask_min_epu8(acc, g0, acc, c0);
        i += 64;
    }
    if (i < len) {
        __mmask64 valid = tail_mask64(len - i);
        __m512i c0 = _mm512_maskz_loadu_epi8(valid, ptr + i);
        if (_mm512_mask_cmpeq_epi8_mask(valid, c0, tgt) != 0) return min_target;
        __mmask64 g0 = _mm512_mask_cmpge_epu8_mask(valid, c0, tgt);
        any_ge |= g0;
        acc = _mm512_mask_min_epu8(acc, g0, acc, c0);
    }
    if (any_ge == 0) return 256;
    return finish_min_ge(acc, true);
}

static BYTE_WM_SIMD_INLINE bool exists_byte_slice(const uint8_t* ptr, size_t len, uint8_t target) {
    if (len == 0) return false;
    const __m512i tgt = _mm512_set1_epi8(static_cast<char>(target));
    size_t i = 0;
    for (; i + 128 <= len; i += 128) {
        __m512i c0 = _mm512_loadu_si512(ptr + i);
        __m512i c1 = _mm512_loadu_si512(ptr + i + 64);
        if ((_mm512_cmpeq_epi8_mask(c0, tgt) | _mm512_cmpeq_epi8_mask(c1, tgt)) != 0) return true;
    }
    if (i + 64 <= len) {
        if (_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr + i), tgt) != 0) return true;
        i += 64;
    }
    if (i < len) {
        __mmask64 valid = tail_mask64(len - i);
        __m512i c0 = _mm512_maskz_loadu_epi8(valid, ptr + i);
        if (_mm512_mask_cmpeq_epi8_mask(valid, c0, tgt) != 0) return true;
    }
    return false;
}

static BYTE_WM_SIMD_INLINE uint32_t exists_multi_slice(const uint8_t* ptr, size_t len,
                                                       const uint8_t* syms, int cnt, uint32_t found_mask) {
    const uint32_t all_found = (1U << cnt) - 1U;
    if (len == 0 || found_mask == all_found) return found_mask;
    if (cnt == 1) return exists_byte_slice(ptr, len, syms[0]) ? 1U : 0U;

    const __m512i t0 = _mm512_set1_epi8(static_cast<char>(syms[0]));
    const __m512i t1 = _mm512_set1_epi8(static_cast<char>(syms[1]));
    const __m512i t2 = _mm512_set1_epi8(static_cast<char>(cnt > 2 ? syms[2] : syms[0]));
    const __m512i t3 = _mm512_set1_epi8(static_cast<char>(cnt > 3 ? syms[3] : syms[0]));

    __mmask64 m0 = 0, m1 = 0, m2 = 0, m3 = 0;
    size_t i = 0;
    while (i + 64 <= len) {
        const size_t chunk_end = std::min(len & ~size_t(63), i + 256);
        for (; i < chunk_end; i += 64) {
            __m512i v = _mm512_loadu_si512(ptr + i);
            m0 |= _mm512_cmpeq_epi8_mask(v, t0);
            m1 |= _mm512_cmpeq_epi8_mask(v, t1);
            if (cnt > 2) m2 |= _mm512_cmpeq_epi8_mask(v, t2);
            if (cnt > 3) m3 |= _mm512_cmpeq_epi8_mask(v, t3);
        }
        if (m0) found_mask |= 1U;
        if (m1) found_mask |= 2U;
        if (cnt > 2 && m2) found_mask |= 4U;
        if (cnt > 3 && m3) found_mask |= 8U;
        if (found_mask == all_found) return found_mask;
    }
    if (i < len) {
        __mmask64 valid = tail_mask64(len - i);
        __m512i v = _mm512_maskz_loadu_epi8(valid, ptr + i);
        if (!(found_mask & 1U) && _mm512_mask_cmpeq_epi8_mask(valid, v, t0)) found_mask |= 1U;
        if (!(found_mask & 2U) && _mm512_mask_cmpeq_epi8_mask(valid, v, t1)) found_mask |= 2U;
        if (cnt > 2 && !(found_mask & 4U) && _mm512_mask_cmpeq_epi8_mask(valid, v, t2)) found_mask |= 4U;
        if (cnt > 3 && !(found_mask & 8U) && _mm512_mask_cmpeq_epi8_mask(valid, v, t3)) found_mask |= 8U;
    }
    return found_mask;
}

static BYTE_WM_SIMD_INLINE void pack_seen_mask(const uint8_t seen[256], uint64_t present[4]) {
    const __m512i zero = _mm512_setzero_si512();
    present[0] = _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(seen + 0), zero);
    present[1] = _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(seen + 64), zero);
    present[2] = _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(seen + 128), zero);
    present[3] = _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(seen + 192), zero);
}

static BYTE_WM_SIMD_INLINE void pack_seen_mask_or(const uint8_t seen[256], uint64_t present[4]) {
    const __m512i zero = _mm512_setzero_si512();
    present[0] |= _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(seen + 0), zero);
    present[1] |= _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(seen + 64), zero);
    present[2] |= _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(seen + 128), zero);
    present[3] |= _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(seen + 192), zero);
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
    uint32_t c = 0;
    for (; c + 32 <= sigma; c += 32) {
        if (filter && filter[c >> 6] == 0) continue;
        __m512i vs = _mm512_loadu_si512(b_s + c);
        __m512i ve = _mm512_loadu_si512(b_e + c);
        uint64_t m32 = static_cast<uint64_t>(_mm512_cmpneq_epi16_mask(vs, ve));
        out[c >> 6] |= (m32 << (c & 63));
    }
    if (c < sigma) {
        __mmask32 valid = (1U << (sigma - c)) - 1U;
        if (!filter || filter[c >> 6] != 0) {
            __m512i vs = _mm512_maskz_loadu_epi16(valid, b_s + c);
            __m512i ve = _mm512_maskz_loadu_epi16(valid, b_e + c);
            uint64_t m = static_cast<uint64_t>(_mm512_mask_cmpneq_epi16_mask(valid, vs, ve));
            out[c >> 6] |= (m << (c & 63));
        }
    }
}

static BYTE_WM_SIMD_INLINE void collect_diff_mask32(const uint32_t* sb_s, const uint16_t* b_s,
                                                    const uint32_t* sb_e, const uint16_t* b_e,
                                                    uint32_t sigma, uint64_t out[4],
                                                    const uint64_t* filter = nullptr) {
    uint32_t c = 0;
    for (; c + 16 <= sigma; c += 16) {
        if (filter && filter[c >> 6] == 0) continue;
        __m512i cs = _mm512_add_epi32(
            _mm512_loadu_si512(sb_s + c),
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_s + c))));
        __m512i ce = _mm512_add_epi32(
            _mm512_loadu_si512(sb_e + c),
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_e + c))));
        uint64_t m16 = static_cast<uint64_t>(_mm512_cmpneq_epi32_mask(cs, ce));
        out[c >> 6] |= (m16 << (c & 63));
    }
    if (c < sigma) {
        __mmask16 valid = static_cast<__mmask16>((1U << (sigma - c)) - 1U);
        if (!filter || filter[c >> 6] != 0) {
            __m512i cs = _mm512_add_epi32(
                _mm512_maskz_loadu_epi32(valid, sb_s + c),
                _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(valid, b_s + c)));
            __m512i ce = _mm512_add_epi32(
                _mm512_maskz_loadu_epi32(valid, sb_e + c),
                _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(valid, b_e + c)));
            uint64_t m = static_cast<uint64_t>(_mm512_mask_cmpneq_epi32_mask(valid, cs, ce));
            out[c >> 6] |= (m << (c & 63));
        }
    }
}

static BYTE_WM_SIMD_INLINE uint32_t find_first_diff16(const uint16_t* b_s, const uint16_t* b_e,
                                                      uint32_t cand_start, uint32_t cand_limit) {
    uint32_t cand = cand_start;
    for (; cand + 32 <= cand_limit; cand += 32) {
        __m512i vs = _mm512_loadu_si512(b_s + cand);
        __m512i ve = _mm512_loadu_si512(b_e + cand);
        __mmask32 m = _mm512_cmpneq_epi16_mask(vs, ve);
        if (m != 0) return cand + static_cast<uint32_t>(__builtin_ctz(m));
    }
    if (cand < cand_limit) {
        __mmask32 valid = static_cast<__mmask32>((1U << (cand_limit - cand)) - 1U);
        __m512i vs = _mm512_maskz_loadu_epi16(valid, b_s + cand);
        __m512i ve = _mm512_maskz_loadu_epi16(valid, b_e + cand);
        __mmask32 m = _mm512_mask_cmpneq_epi16_mask(valid, vs, ve);
        if (m != 0) return cand + static_cast<uint32_t>(__builtin_ctz(m));
    }
    return cand_limit;
}

static BYTE_WM_SIMD_INLINE uint32_t find_first_diff32(const uint32_t* sb_s, const uint16_t* b_s,
                                                      const uint32_t* sb_e, const uint16_t* b_e,
                                                      uint32_t cand_start, uint32_t cand_limit) {
    uint32_t cand = cand_start;
    for (; cand + 16 <= cand_limit; cand += 16) {
        __m512i cs = _mm512_add_epi32(
            _mm512_loadu_si512(sb_s + cand),
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_s + cand))));
        __m512i ce = _mm512_add_epi32(
            _mm512_loadu_si512(sb_e + cand),
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_e + cand))));
        __mmask16 m = _mm512_cmpneq_epi32_mask(cs, ce);
        if (m != 0) return cand + static_cast<uint32_t>(__builtin_ctz(m));
    }
    if (cand < cand_limit) {
        __mmask16 valid = static_cast<__mmask16>((1U << (cand_limit - cand)) - 1U);
        __m512i cs = _mm512_add_epi32(
            _mm512_maskz_loadu_epi32(valid, sb_s + cand),
            _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(valid, b_s + cand)));
        __m512i ce = _mm512_add_epi32(
            _mm512_maskz_loadu_epi32(valid, sb_e + cand),
            _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(valid, b_e + cand)));
        __mmask16 m = _mm512_mask_cmpneq_epi32_mask(valid, cs, ce);
        if (m != 0) return cand + static_cast<uint32_t>(__builtin_ctz(m));
    }
    return cand_limit;
}

static BYTE_WM_SIMD_INLINE void rank_all_combine_4x(const uint32_t* sb_cnt, const uint16_t* b_cnt,
                                                    const uint16_t h[4][256], bool subtract,
                                                    uint32_t out_ranks[256]) {
    for (int c = 0; c < 256; c += 16) {
        __m512i base = _mm512_add_epi32(
            _mm512_loadu_si512(sb_cnt + c),
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_cnt + c))));
        __m256i s01 = _mm256_add_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(h[0] + c)),
                                       _mm256_load_si256(reinterpret_cast<const __m256i*>(h[1] + c)));
        __m256i s23 = _mm256_add_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(h[2] + c)),
                                       _mm256_load_si256(reinterpret_cast<const __m256i*>(h[3] + c)));
        __m512i tail32 = _mm512_cvtepu16_epi32(_mm256_add_epi16(s01, s23));
        __m512i res = subtract ? _mm512_sub_epi32(base, tail32) : _mm512_add_epi32(base, tail32);
        _mm512_storeu_si512(out_ranks + c, res);
    }
}

static BYTE_WM_SIMD_INLINE void rank_all_combine_1x(const uint32_t* sb_cnt, const uint16_t* b_cnt,
                                                    const uint16_t h[256], uint32_t sigma,
                                                    bool subtract, uint32_t out_ranks[256]) {
    uint32_t c = 0;
    for (; c + 16 <= sigma; c += 16) {
        __m512i base = _mm512_add_epi32(
            _mm512_loadu_si512(sb_cnt + c),
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_cnt + c))));
        __m512i tail32 = _mm512_cvtepu16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(h + c)));
        __m512i res = subtract ? _mm512_sub_epi32(base, tail32) : _mm512_add_epi32(base, tail32);
        _mm512_storeu_si512(out_ranks + c, res);
    }
    if (c < sigma) {
        __mmask16 valid = static_cast<__mmask16>((1U << (sigma - c)) - 1U);
        __m512i base = _mm512_add_epi32(
            _mm512_maskz_loadu_epi32(valid, sb_cnt + c),
            _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(valid, b_cnt + c)));
        __m512i tail32 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(valid, h + c));
        __m512i res = subtract ? _mm512_sub_epi32(base, tail32) : _mm512_add_epi32(base, tail32);
        _mm512_mask_storeu_epi32(out_ranks + c, valid, res);
    }
}

static BYTE_WM_SIMD_INLINE void scan_8buckets(const uint8_t* ptr, size_t len, size_t shift,
                                              size_t num_buckets, uint64_t* res) {
    if (len == 0 || num_buckets == 0) return;
    const __m512i mask = _mm512_set1_epi8(static_cast<char>(0xFFU << shift));
    const __m512i t0 = _mm512_set1_epi8(static_cast<char>(0U << shift));
    const __m512i t1 = _mm512_set1_epi8(static_cast<char>(1U << shift));
    const __m512i t2 = _mm512_set1_epi8(static_cast<char>(2U << shift));
    const __m512i t3 = _mm512_set1_epi8(static_cast<char>(3U << shift));
    const __m512i t4 = _mm512_set1_epi8(static_cast<char>(4U << shift));
    const __m512i t5 = _mm512_set1_epi8(static_cast<char>(5U << shift));
    const __m512i t6 = _mm512_set1_epi8(static_cast<char>(6U << shift));
    const __m512i t7 = _mm512_set1_epi8(static_cast<char>(7U << shift));

    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i zero = _mm512_setzero_si512();
    uint64_t totals[8] = {0};
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        __m512i a4 = zero, a5 = zero, a6 = zero, a7 = zero;
        const size_t batch_end = std::min(len & ~size_t(63), i + 255 * 64);
        for (; i < batch_end; i += 64) {
            __m512i b = _mm512_and_si512(_mm512_loadu_si512(ptr + i), mask);
            a0 = _mm512_mask_add_epi8(a0, _mm512_cmpeq_epi8_mask(b, t0), a0, ones);
            a1 = _mm512_mask_add_epi8(a1, _mm512_cmpeq_epi8_mask(b, t1), a1, ones);
            a2 = _mm512_mask_add_epi8(a2, _mm512_cmpeq_epi8_mask(b, t2), a2, ones);
            a3 = _mm512_mask_add_epi8(a3, _mm512_cmpeq_epi8_mask(b, t3), a3, ones);
            a4 = _mm512_mask_add_epi8(a4, _mm512_cmpeq_epi8_mask(b, t4), a4, ones);
            a5 = _mm512_mask_add_epi8(a5, _mm512_cmpeq_epi8_mask(b, t5), a5, ones);
            a6 = _mm512_mask_add_epi8(a6, _mm512_cmpeq_epi8_mask(b, t6), a6, ones);
            a7 = _mm512_mask_add_epi8(a7, _mm512_cmpeq_epi8_mask(b, t7), a7, ones);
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
        __mmask64 valid = tail_mask64(len - i);
        __m512i b = _mm512_and_si512(_mm512_maskz_loadu_epi8(valid, ptr + i), mask);
        totals[0] += static_cast<uint64_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, b, t0)));
        totals[1] += static_cast<uint64_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, b, t1)));
        totals[2] += static_cast<uint64_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, b, t2)));
        totals[3] += static_cast<uint64_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, b, t3)));
        totals[4] += static_cast<uint64_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, b, t4)));
        totals[5] += static_cast<uint64_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, b, t5)));
        totals[6] += static_cast<uint64_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, b, t6)));
        totals[7] += static_cast<uint64_t>(_mm_popcnt_u64(_mm512_mask_cmpeq_epi8_mask(valid, b, t7)));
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
        size_t c = c_lo;
        if (c_lo + 16 <= c_hi) {
            __m512i vsum = _mm512_setzero_si512();
            for (; c + 16 <= c_hi; c += 16) {
                __m512i cs = _mm512_add_epi32(
                    _mm512_loadu_si512(sb_s + c),
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_s + c))));
                __m512i ce = _mm512_add_epi32(
                    _mm512_loadu_si512(sb_e + c),
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_e + c))));
                vsum = _mm512_add_epi32(vsum, _mm512_sub_epi32(ce, cs));
            }
            acc = static_cast<uint64_t>(_mm512_reduce_add_epi32(vsum));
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
    for (int c = 0; c < 256; c += 16) {
        __m512i cs = _mm512_add_epi32(
            _mm512_loadu_si512(sb_s + c),
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_s + c))));
        __m512i ce = _mm512_add_epi32(
            _mm512_loadu_si512(sb_e + c),
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_e + c))));
        __m512i cur = _mm512_loadu_si512(counts + c);
        _mm512_storeu_si512(counts + c, _mm512_add_epi32(cur, _mm512_sub_epi32(ce, cs)));
    }
}

static BYTE_WM_SIMD_INLINE uint16_t soarle_find_run_small(const uint8_t* ends, uint16_t R, uint16_t off) {
    const __m512i off_v = _mm512_set1_epi16(static_cast<int16_t>(off));
    for (uint16_t base = 0; base < R; base += 32) {
        __mmask32 valid = (base + 32 <= R) ? ~__mmask32(0) : static_cast<__mmask32>((1U << (R - base)) - 1U);
        __m512i v = _mm512_maskz_loadu_epi16(valid, ends + static_cast<size_t>(base) * 2);
        __mmask32 m = _mm512_mask_cmpgt_epu16_mask(valid, v, off_v);
        if (m) return static_cast<uint16_t>(base + __builtin_ctz(m));
    }
    return static_cast<uint16_t>(R - 1);
}

static BYTE_WM_SIMD_INLINE uint32_t soarle_count_le32(const uint8_t* ends, const uint8_t* vals, uint16_t R,
                                                      size_t s, size_t e, uint8_t c) {
    uint32_t total = 0;
    const __mmask64 valid = tail_mask64(R);
    const __m512i tgt = _mm512_set1_epi8(static_cast<char>(c));
    __m512i v = _mm512_maskz_loadu_epi8(valid, vals);
    uint64_t mask = _mm512_mask_cmpeq_epi8_mask(valid, v, tgt);
    while (mask) {
        uint32_t r = static_cast<uint32_t>(__builtin_ctzll(mask));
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
    const __m512i tgt = _mm512_set1_epi8(static_cast<char>(c));
    while (cur < end_r) {
        size_t chunk_len = std::min<size_t>(64, end_r - cur);
        __mmask64 valid = tail_mask64(chunk_len);
        __m512i v = _mm512_maskz_loadu_epi8(valid, vals + cur);
        uint64_t mask = _mm512_mask_cmpeq_epi8_mask(valid, v, tgt);
        while (mask) {
            uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(mask));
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
    const __m512i tgt = _mm512_set1_epi8(static_cast<char>(c));
    size_t cur = 0;
    while (cur < R) {
        size_t chunk_len = std::min<size_t>(64, R - cur);
        __mmask64 valid = tail_mask64(chunk_len);
        __m512i v = _mm512_maskz_loadu_epi8(valid, vals + cur);
        uint64_t mask = _mm512_mask_cmpeq_epi8_mask(valid, v, tgt);
        while (mask) {
            uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(mask));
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

#endif // BYTE_WM_SIMD_AVX512_KERNELS_HPP
