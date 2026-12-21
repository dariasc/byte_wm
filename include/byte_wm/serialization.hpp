/*
 * serialization.hpp
 *
 * Binary POD and vector serialization helpers for byte_wm.
 */

#ifndef BYTE_WM_SERIALIZATION_HPP
#define BYTE_WM_SERIALIZATION_HPP

#include <cstddef>
#include <iostream>
#include <vector>

namespace byte_wm::detail {

template <class T>
inline size_t write_pod(const T& val, std::ostream& out) {
    out.write(reinterpret_cast<const char*>(&val), sizeof(T));
    return sizeof(T);
}

template <class T>
inline void read_pod(T& val, std::istream& in) {
    in.read(reinterpret_cast<char*>(&val), sizeof(T));
}

template <class T, class Alloc>
inline size_t write_pod_vec(const std::vector<T, Alloc>& vec, std::ostream& out) {
    size_t sz = vec.size();
    size_t written = write_pod(sz, out);
    if (sz > 0) {
        out.write(reinterpret_cast<const char*>(vec.data()), sz * sizeof(T));
        written += sz * sizeof(T);
    }
    return written;
}

template <class T, class Alloc>
inline void read_pod_vec(std::vector<T, Alloc>& vec, std::istream& in) {
    size_t sz = 0;
    read_pod(sz, in);
    vec.resize(sz);
    if (sz > 0) {
        in.read(reinterpret_cast<char*>(vec.data()), sz * sizeof(T));
    }
}

} // namespace byte_wm::detail

#endif // BYTE_WM_SERIALIZATION_HPP
