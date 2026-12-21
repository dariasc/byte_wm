/*
 * simd_kernels.hpp
 *
 * Compile-time SIMD backend selection for byte_wm.
 *
 * Override manually with one of:
 *   -DBYTE_WM_SIMD_AVX512
 *   -DBYTE_WM_SIMD_AVX2
 *   -DBYTE_WM_SIMD_SSE4   (or legacy -DBYTE_WM_NO_AVX2)
 *
 * Otherwise, defaults to AVX-512 (if F/BW/VL/DQ are enabled by compiler flags),
 * else AVX2 (unless BYTE_WM_NO_AVX2 is set), else SSE4.1.
 */

#ifndef BYTE_WM_SIMD_KERNELS_HPP
#define BYTE_WM_SIMD_KERNELS_HPP

#include <cstdint>
#include <cstring>
#include <immintrin.h>

#if defined(BYTE_WM_SIMD_SSE4) || defined(BYTE_WM_NO_AVX2)
#define BYTE_WM_USE_SSE4 1
#define BYTE_WM_SIMD_NAME "sse4.1"
#elif defined(BYTE_WM_SIMD_AVX512) || \
    (!defined(BYTE_WM_SIMD_AVX2) && \
     defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__))
#define BYTE_WM_USE_AVX512 1
#define BYTE_WM_SIMD_NAME "avx512"
#else
#define BYTE_WM_USE_AVX2 1
#define BYTE_WM_SIMD_NAME "avx2"
#endif

#include <byte_wm/simd/target_push.hpp>

#if defined(__GNUC__) || defined(__clang__)
#define BYTE_WM_SIMD_INLINE_COMMON __attribute__((always_inline)) inline
#else
#define BYTE_WM_SIMD_INLINE_COMMON inline
#endif

namespace byte_wm::detail::simd {

static BYTE_WM_SIMD_INLINE_COMMON uint16_t load_u16_le(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static BYTE_WM_SIMD_INLINE_COMMON size_t select_in_word64(uint64_t w, uint32_t r) {
#if defined(BYTE_WM_USE_SSE4)
    for (uint32_t k = 0; k < r; ++k) w &= w - 1;
    return static_cast<size_t>(__builtin_ctzll(w));
#else
    return static_cast<size_t>(__builtin_ctzll(_pdep_u64(1ULL << r, w)));
#endif
}

static BYTE_WM_SIMD_INLINE_COMMON int extract_mask_bytes(const uint64_t mask[4], uint8_t* out) {
    int n = 0;
    for (int w = 0; w < 4; ++w) {
        uint64_t m = mask[w];
        while (m) {
            out[n++] = static_cast<uint8_t>(w * 64 + __builtin_ctzll(m));
            m &= m - 1;
        }
    }
    return n;
}

#if !defined(BYTE_WM_USE_SSE4)
static BYTE_WM_SIMD_INLINE_COMMON bool intersect_mask256(uint64_t common[4], const uint64_t other[4]) {
    __m256i vc = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(common)),
                                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(other)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(common), vc);
    return !_mm256_testz_si256(vc, vc);
}

static BYTE_WM_SIMD_INLINE_COMMON bool compute_missing_mask256(const uint64_t common[4],
                                                               const uint64_t block_present[4],
                                                               uint64_t miss_arr[4]) {
    __m256i vc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(common));
    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block_present));
    __m256i missing = _mm256_andnot_si256(vb, vc);
    if (_mm256_testz_si256(missing, missing)) return true;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(miss_arr), missing);
    return false;
}
#endif

} // namespace byte_wm::detail::simd

#if defined(BYTE_WM_USE_SSE4)
#include <byte_wm/simd/sse4_kernels.hpp>
#elif defined(BYTE_WM_USE_AVX512)
#include <byte_wm/simd/avx512_kernels.hpp>
#else
#include <byte_wm/simd/avx2_kernels.hpp>
#endif

namespace byte_wm::detail::simd {

static BYTE_WM_SIMD_INLINE_COMMON void count_bytes_multi(
    const uint8_t* ptr, size_t len, const uint8_t* syms, int m, uint32_t* out) {
    int t = 0;
    for (; t + 4 <= m; t += 4) {
        count_bytes_multi4(ptr, len, syms + t, out + t);
    }
    if (t + 2 <= m) {
        count_bytes_multi2(ptr, len, syms[t], syms[t + 1], out[t], out[t + 1]);
        t += 2;
    }
    if (t < m) {
        out[t] = (len > 0) ? count_bytes(ptr, len, syms[t]) : 0U;
    }
}

} // namespace byte_wm::detail::simd

#undef BYTE_WM_SIMD_INLINE_COMMON

#include <byte_wm/simd/target_pop.hpp>

#endif // BYTE_WM_SIMD_KERNELS_HPP
