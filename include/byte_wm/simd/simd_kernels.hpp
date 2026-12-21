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

// NOTE: #pragma GCC target(...) does not macro-expand, so string literals must be used directly.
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

} // namespace byte_wm::detail::simd

#undef BYTE_WM_SIMD_INLINE_COMMON

#if defined(BYTE_WM_USE_SSE4)
#include <byte_wm/simd/sse4_kernels.hpp>
#elif defined(BYTE_WM_USE_AVX512)
#include <byte_wm/simd/avx512_kernels.hpp>
#else
#include <byte_wm/simd/avx2_kernels.hpp>
#endif

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif // BYTE_WM_SIMD_KERNELS_HPP
