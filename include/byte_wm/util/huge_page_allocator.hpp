/*
 * huge_page_allocator.hpp
 *
 * Allocator requesting transparent huge pages (MADV_HUGEPAGE) on Linux for
 * allocations >= 2 MiB.
 */

#ifndef BYTE_WM_UTIL_HUGE_PAGE_ALLOCATOR_HPP
#define BYTE_WM_UTIL_HUGE_PAGE_ALLOCATOR_HPP

#include <cstddef>
#include <cstdlib>
#include <new>
#if defined(__linux__)
#include <sys/mman.h>
#endif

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

#endif // BYTE_WM_UTIL_HUGE_PAGE_ALLOCATOR_HPP
