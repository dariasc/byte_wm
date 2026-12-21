/*
 * target_pop.hpp
 *
 * Intentionally unguarded header: pops the SIMD target attribute pushed by
 * <byte_wm/simd/target_push.hpp>.
 */

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
