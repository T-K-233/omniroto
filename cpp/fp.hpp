// numpy 2.5.5 operation orders, bit for bit; module.cpp and bvh.cpp build with -ffp-contract=off.
#pragma once

#include <cmath>

namespace roto::fp {
inline double maximum(double a, double b) { return (a >= b || std::isnan(a)) ? a : b; }
inline double minimum(double a, double b) { return (a <= b || std::isnan(a)) ? a : b; }

inline double norm3(const double *x) { return std::sqrt(std::fma(x[2], x[2], std::fma(x[1], x[1], x[0] * x[0]))); }

inline double dot3_row(const double *u, const double *v) { return (u[0] * v[0] + u[1] * v[1]) + u[2] * v[2]; }

inline double norm3_row(const double *x) { return std::sqrt(dot3_row(x, x)); }

inline double einsum_last(double p0, double p1, double p2) { return (p0 + p2) + (p1 + 0.0); }
inline double einsum_strided(double p0, double p1, double p2) { return ((0.0 + p0) + p1) + p2; }

inline double rowdot(const double *row, const double *p) {
  return einsum_last(row[0] * p[0], row[1] * p[1], row[2] * p[2]);
}
inline double coldot(const double *col, const double *x, long sx = 1) {
  return einsum_strided(col[0] * x[0], col[3] * x[sx], col[6] * x[2 * sx]);
}

inline double matmul3(const double *a, const double *x, long sx) {
  return std::fma(a[2], x[2 * sx], std::fma(a[1], x[sx], std::fma(a[0], x[0], 0.0)));
}

inline double gemv3(const double *x, const double *c, long m, long j) {
  if (j < m / 4 * 4) return (std::fma(c[0], x[0], c[m] * x[1]) + c[2 * m] * x[2]) + 0.0;
  return std::fma(c[2 * m], x[2], std::fma(c[m], x[1], std::fma(c[0], x[0], 0.0)));
}

// numpy's pairwise_sum (BSD-3-Clause, licenses/numpy.txt)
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

}

