/*
 * target_push.hpp
 *
 * Intentionally unguarded header: pushes the active SIMD target attribute
 * for byte_wm functions. Pair with <byte_wm/simd/target_pop.hpp>.
 *
 * NOTE: #pragma GCC target(...) does not macro-expand, so string literals
 * must be used directly.
 */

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
