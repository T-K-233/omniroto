// Scalar operation orders of numpy 2.5.5 with OpenBLAS on AMD Zen 4. The point kernels of module.cpp and bvh.cpp take
// their arithmetic from here, so each gives the bits of the numpy expression it implements. These two files build with
// -ffp-contract=off: a * b + c rounds twice, and an fma is spelled std::fma.
#pragma once

#include <cmath>

namespace roto::fp {

// np.maximum and np.minimum of two values: a NaN in either gives NaN; of two equal values, the first.
inline double maximum(double a, double b) { return (a >= b || std::isnan(a)) ? a : b; }
inline double minimum(double a, double b) { return (a <= b || std::isnan(a)) ? a : b; }

// np.linalg.norm(x) of one 3-vector: the square root of x . x as numpy's stacked matmul computes it, an fma chain.
inline double norm3(const double *x) { return std::sqrt(std::fma(x[2], x[2], std::fma(x[1], x[1], x[0] * x[0]))); }

// (u * v).sum(axis=-1) of two 3-vectors: the products summed left to right.
inline double dot3_row(const double *u, const double *v) { return (u[0] * v[0] + u[1] * v[1]) + u[2] * v[2]; }

// One row of np.linalg.norm(X, axis=1) of an (n, 3) array.
inline double norm3_row(const double *x) { return std::sqrt(dot3_row(x, x)); }

// The three products p0, p1, p2 of one output of a 3-term np.einsum contraction, summed in numpy's order.
// Contraction over the last, contiguous axis of the first operand ("nij,nj->ni"): pairwise lanes, (p0 + p2) + (p1 + 0).
inline double einsum_last(double p0, double p1, double p2) { return (p0 + p2) + (p1 + 0.0); }
// Contraction over a strided axis ("nki,nk->ni", "nki,nkj->nij", "nij,ni->nj"): a running sum from zero.
inline double einsum_strided(double p0, double p1, double p2) { return ((0.0 + p0) + p1) + p2; }

// (A p)_i of a row-major 3x3 A, row = A + 3 i ("nij,nj->ni", einsum_last).
inline double rowdot(const double *row, const double *p) {
  return einsum_last(row[0] * p[0], row[1] * p[1], row[2] * p[2]);
}
// (A' x)_i of a row-major 3x3 A, col = A + i ("nki,nk->ni", einsum_strided); x has stride sx (3: a column of a
// row-major 3x3 B, for (A' B)_ij, "nki,nkj->nij").
inline double coldot(const double *col, const double *x, long sx = 1) {
  return einsum_strided(col[0] * x[0], col[3] * x[sx], col[6] * x[2 * sx]);
}

// One entry of the stacked matmul (n, 3, 3) @ (n, 3, m) (OpenBLAS dgemm): an fma chain from +0 over a row a and a
// column x (stride sx).
inline double matmul3(const double *a, const double *x, long sx) {
  return std::fma(a[2], x[2 * sx], std::fma(a[1], x[sx], std::fma(a[0], x[0], 0.0)));
}

// Column j of x @ J for a 3-vector x and a C-contiguous (3, m) matrix J (OpenBLAS dgemv; the column c = J[:, j] has
// stride m): the columns below 4 floor(m / 4) sum (fma(c0, x0, c1 x1) + c2 x2) + 0, the others are an fma chain
// from +0.
inline double gemv3(const double *x, const double *c, long m, long j) {
  if (j < m / 4 * 4) return (std::fma(c[0], x[0], c[m] * x[1]) + c[2 * m] * x[2]) + 0.0;
  return std::fma(c[2 * m], x[2], std::fma(c[m], x[1], std::fma(c[0], x[0], 0.0)));
}

// x.sum() of a contiguous run of n values, a port of numpy's pairwise_sum (numpy/_core/src/umath/loops_utils.h.src,
// BSD-3-Clause, licenses/numpy.txt): below 8 values a running sum from -0; up to 128
// values 8 running sums over the blocks of 8, combined pairwise, then the rest added in order; above 128 the sum of
// the two halves, the first a multiple of 8 long.
inline double row_sum(const double *x, long n) {
  if (n > 128) {
    long h = n / 2;
    h -= h % 8;
    return row_sum(x, h) + row_sum(x + h, n - h);
  }
  if (n < 8) {
    double s = -0.0;
    for (long i = 0; i < n; i++) s = s + x[i];
    return s;
  }
  double r[8];
  for (int k = 0; k < 8; k++) r[k] = x[k];
  long i = 8;
  for (; i < n - n % 8; i += 8)
    for (int k = 0; k < 8; k++) r[k] = r[k] + x[i + k];
  double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
  for (; i < n; i++) s = s + x[i];
  return s;
}

}  // namespace roto::fp
