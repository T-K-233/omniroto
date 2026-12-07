// Binding entry of each source file and the array helpers they share.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;

void bind_pairs(nb::module_ &m);   // pairs.cpp: collision pair distances and gradients
void bind_frame(nb::module_ &m);   // frame.cpp: frame linearisation
void bind_ocp(nb::module_ &m);     // ocp.cpp: HPIPM fill and solve of the step QPs
void bind_pieces(nb::module_ &m);  // pieces.cpp: signed distance to a convex hull
void bind_bvh(nb::module_ &m);     // bvh.cpp: SOMA BVH parsing

namespace roto {

// Read-only C-contiguous CPU array argument of T with shape S (-1: any length).
template <class T, std::ptrdiff_t... S>
using Arr = nb::ndarray<const T, nb::shape<S...>, nb::c_contig, nb::device::cpu>;
template <std::ptrdiff_t... S>
using In = Arr<double, S...>;
using Stack = In<-1, -1, -1>;   // stack of matrices, e.g. body Jacobians (nbody, 3, nv)
using Ints = Arr<int64_t, -1>;
using Bools = Arr<bool, -1>;
using Out = nb::ndarray<nb::numpy, double>;

// Uninitialised numpy array of T with the given shape; the array owns its memory.
template <class T = double>
nb::ndarray<nb::numpy, T> new_array(std::initializer_list<size_t> shape) {
  size_t n = 1;
  for (size_t k : shape) n *= k;
  T *p = new T[n];
  nb::capsule owner(p, [](void *q) noexcept { delete[] static_cast<T *>(q); });
  return nb::ndarray<nb::numpy, T>(p, shape.size(), shape.begin(), owner);
}

// IndexError(what) unless each of the n indices at p is in [0, limit).
inline void check_range(const int64_t *p, size_t n, size_t limit, const char *what) {
  for (size_t i = 0; i < n; i++)
    if (p[i] < 0 || size_t(p[i]) >= limit) throw nb::index_error(what);
}

// Numpy array of the given shape holding a copy of v.
template <class T>
nb::ndarray<nb::numpy, T> to_array(const std::vector<T> &v, std::initializer_list<size_t> shape) {
  nb::ndarray<nb::numpy, T> out = new_array<T>(shape);
  std::copy(v.begin(), v.end(), out.data());
  return out;
}

}  // namespace roto
