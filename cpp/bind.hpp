#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;

void bind_bvh(nb::module_ &m);
void bind_engine(nb::module_ &m);

namespace roto {
template <class T, std::ptrdiff_t... S>
using Arr = nb::ndarray<const T, nb::shape<S...>, nb::c_contig, nb::device::cpu>;
template <std::ptrdiff_t... S>
using In = Arr<double, S...>;
using Stack = In<-1, -1, -1>;
using Ints = Arr<int64_t, -1>;
using Bools = Arr<bool, -1>;
using Out = nb::ndarray<nb::numpy, double>;

template <class T = double>
nb::ndarray<nb::numpy, T> new_array(std::initializer_list<size_t> shape) {
  size_t n = 1;
  for (size_t k : shape) n *= k;
  T *p = new T[n];
  nb::capsule owner(p, [](void *q) noexcept { delete[] static_cast<T *>(q); });
  return nb::ndarray<nb::numpy, T>(p, shape.size(), shape.begin(), owner);
}

inline void check_range(const int64_t *p, size_t n, size_t limit, const char *what) {
  for (size_t i = 0; i < n; i++)
    if (p[i] < 0 || size_t(p[i]) >= limit) throw nb::index_error(what);
}

template <class T>
nb::ndarray<nb::numpy, T> to_array(const std::vector<T> &v, std::initializer_list<size_t> shape) {
  nb::ndarray<nb::numpy, T> out = new_array<T>(shape);
  std::copy(v.begin(), v.end(), out.data());
  return out;
}

}

