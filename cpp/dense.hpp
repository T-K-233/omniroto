// Dense kernels for blocks of a few dozen rows (the frames of the step QP, qp.hpp): column-major storage with any
// leading dimension, AVX2 and FMA. Every kernel reduces to one product, C -= A B' (add: C += A B'), that keeps
// twelve sums in registers. A matrix of fewer than four rows takes a plain loop.
#pragma once

#include <algorithm>
#include <cmath>

#include <immintrin.h>

namespace roto::dense {

// C -= A B' on 4 NR rows and NC columns: A (4 NR, k) at lda, B (NC, k) at ldb. keep: the leading rows of the block
// that stay as they are (a last block that overlaps the block before it).
template <int NR, int NC>
inline void block(const double *A, long lda, const double *B, long ldb, long k, double *C, long ldc, int keep, bool add) {
  __m256d acc[NC][NR];
  for (int c = 0; c < NC; c++)
    for (int r = 0; r < NR; r++) acc[c][r] = _mm256_setzero_pd();
  for (long p = 0; p < k; p++, A += lda, B += ldb) {
    __m256d a[NR];
    for (int r = 0; r < NR; r++) a[r] = _mm256_loadu_pd(A + 4 * r);
    for (int c = 0; c < NC; c++) {
      const __m256d b = _mm256_broadcast_sd(B + c);
      for (int r = 0; r < NR; r++) acc[c][r] = _mm256_fmadd_pd(a[r], b, acc[c][r]);
    }
  }
  static const long long lanes[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
  const __m256d old_mask = _mm256_castsi256_pd(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(lanes + 4 - keep)));
  for (int c = 0; c < NC; c++)
    for (int r = 0; r < NR; r++) {
      double *dst = C + c * ldc + 4 * r;
      const __m256d old = _mm256_loadu_pd(dst);
      const __m256d sum = add ? _mm256_add_pd(old, acc[c][r]) : _mm256_sub_pd(old, acc[c][r]);
      _mm256_storeu_pd(dst, _mm256_blendv_pd(sum, old, old_mask));
    }
}

template <int NR>
inline void block_cols(long nc, const double *A, long lda, const double *B, long ldb, long k, double *C, long ldc,
                       int keep, bool add) {
  switch (nc) {
    case 4: return block<NR, 4>(A, lda, B, ldb, k, C, ldc, keep, add);
    case 3: return block<NR, 3>(A, lda, B, ldb, k, C, ldc, keep, add);
    case 2: return block<NR, 2>(A, lda, B, ldb, k, C, ldc, keep, add);
    default: return block<NR, 1>(A, lda, B, ldb, k, C, ldc, keep, add);
  }
}

// The rows [i0, m) of C (m, nc <= 4) -= A (m, k) B' (B: nc, k). upper: A is upper triangular, so the rows from i on
// start at its column i.
inline void strip(long i0, long m, long nc, long k, const double *A, long lda, const double *B, long ldb, double *C,
                  long ldc, bool upper, bool add = false) {
  if (m < 4) {
    for (long c = 0; c < nc; c++)
      for (long p = 0; p < k; p++)
        for (long i = i0; i < m; i++) C[c * ldc + i] += (add ? 1.0 : -1.0) * (A[p * lda + i] * B[p * ldb + c]);
    return;
  }
  long i = i0;
  auto at = [&](long row, auto &&run) {
    const long p = upper ? std::min(row, k) : 0;
    run(A + p * lda + row, B + p * ldb, k - p, C + row);
  };
  for (; i + 12 <= m; i += 12)
    at(i, [&](const double *a, const double *b, long kk, double *c) { block_cols<3>(nc, a, lda, b, ldb, kk, c, ldc, 0, add); });
  if (i + 8 <= m) {
    at(i, [&](const double *a, const double *b, long kk, double *c) { block_cols<2>(nc, a, lda, b, ldb, kk, c, ldc, 0, add); });
    i += 8;
  }
  if (i + 4 <= m) {
    at(i, [&](const double *a, const double *b, long kk, double *c) { block_cols<1>(nc, a, lda, b, ldb, kk, c, ldc, 0, add); });
    i += 4;
  }
  if (i < m)
    at(m - 4, [&](const double *a, const double *b, long kk, double *c) {
      block_cols<1>(nc, a, lda, b, ldb, kk, c, ldc, int(4 - (m - i)), add);
    });
}

// C (m, n) -= A (m, k) B' (B: n, k).
inline void gemm_nt(long m, long n, long k, const double *A, long lda, const double *B, long ldb, double *C, long ldc,
                    bool upper = false) {
  for (long j = 0; j < n; j += 4) strip(0, m, std::min(4L, n - j), k, A, lda, B + j, ldb, C + j * ldc, ldc, upper);
}

// The lower triangle of C (m, m) -= A A' (A: m, k); the entries above the diagonal inside a block of four columns
// change too.
inline void syrk_ln(long m, long k, const double *A, long lda, double *C, long ldc, bool upper = false,
                    bool add = false) {
  for (long j = 0; j < m; j += 4)
    strip(j, m, std::min(4L, m - j), k, A, lda, A + j, lda, C + j * ldc, ldc, upper, add);
}

// B (m, n) <- B L^-T for the lower triangle of L (n, n). upper: B is upper triangular (a diagonal, say) and stays so.
inline void trsm_rlt(long m, long n, const double *L, long ldl, double *B, long ldb, bool upper = false) {
  for (long j = 0; j < n; j += 4) {
    const long nc = std::min(4L, n - j), rows = upper ? std::min(m, j + nc) : m;
    strip(0, rows, nc, j, B, ldb, L + j, ldl, B + j * ldb, ldb, upper);
    for (long c = j; c < j + nc; c++) {
      double *x = B + c * ldb;
      for (long q = j; q < c; q++) {
        const double l = L[q * ldl + c], *y = B + q * ldb;
        for (long i = 0; i < rows; i++) x[i] -= y[i] * l;
      }
      const double inv = 1.0 / L[c * ldl + c];
      for (long i = 0; i < rows; i++) x[i] *= inv;
    }
  }
}

// The lower triangle of A (n, n) <- its Cholesky factor -> whether A is positive definite.
inline bool potrf_l(long n, double *A, long lda) {
  for (long j = 0; j < n; j += 4) {
    const long nc = std::min(4L, n - j);
    strip(j, n, nc, j, A, lda, A + j, lda, A + j * lda, lda, false);
    for (long c = j; c < j + nc; c++) {
      double *x = A + c * lda;
      for (long q = j; q < c; q++) {
        const double l = A[q * lda + c], *y = A + q * lda;
        for (long i = c; i < n; i++) x[i] -= y[i] * l;
      }
      if (!(x[c] > 0.0)) return false;
      const double d = std::sqrt(x[c]), inv = 1.0 / d;
      x[c] = d;
      for (long i = c + 1; i < n; i++) x[i] *= inv;
    }
  }
  return true;
}

inline double sum4(__m256d v) {   // (v0 + v1) + (v2 + v3)
  const __m128d lo = _mm256_castpd256_pd128(v), hi = _mm256_extractf128_pd(v, 1);
  return _mm_cvtsd_f64(_mm_add_sd(_mm_hadd_pd(lo, lo), _mm_hadd_pd(hi, hi)));
}

// y (m) = A' x (mode 0), y += A' x (mode 1) or y -= A' x (mode -1) for A (n, m) and x (n): the columns of A times
// x, four columns at a time.
inline void dots(long n, long m, const double *A, long lda, const double *x, double *y, int mode) {
  const long n4 = n & ~3L;
  auto put = [&](double *out, double r) { *out = mode == 0 ? r : mode > 0 ? *out + r : *out - r; };
  long j = 0;
  for (; j + 4 <= m; j += 4) {
    const double *a0 = A + j * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
    __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
    for (long i = 0; i < n4; i += 4) {
      const __m256d xv = _mm256_loadu_pd(x + i);
      s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + i), xv, s0), s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + i), xv, s1);
      s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + i), xv, s2), s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a3 + i), xv, s3);
    }
    double r[4] = {sum4(s0), sum4(s1), sum4(s2), sum4(s3)};
    for (long i = n4; i < n; i++)
      r[0] = std::fma(a0[i], x[i], r[0]), r[1] = std::fma(a1[i], x[i], r[1]), r[2] = std::fma(a2[i], x[i], r[2]),
      r[3] = std::fma(a3[i], x[i], r[3]);
    for (int c = 0; c < 4; c++) put(y + j + c, r[c]);
  }
  for (; j < m; j++) {
    const double *a = A + j * lda;
    __m256d s0 = _mm256_setzero_pd();
    for (long i = 0; i < n4; i += 4) s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(x + i), s0);
    double r = sum4(s0);
    for (long i = n4; i < n; i++) r = std::fma(a[i], x[i], r);
    put(y + j, r);
  }
}

// y (n) += sign A x for A (n, m) and x (m): the columns of A scaled by x, four columns at a time.
inline void axpys(long n, long m, const double *A, long lda, const double *x, double *y, double sign) {
  const long n4 = n & ~3L;
  long j = 0;
  for (; j + 4 <= m; j += 4) {
    const double *a0 = A + j * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
    const double c0 = sign * x[j], c1 = sign * x[j + 1], c2 = sign * x[j + 2], c3 = sign * x[j + 3];
    const __m256d x0 = _mm256_set1_pd(c0), x1 = _mm256_set1_pd(c1), x2 = _mm256_set1_pd(c2), x3 = _mm256_set1_pd(c3);
    for (long i = 0; i < n4; i += 4) {
      __m256d v = _mm256_loadu_pd(y + i);
      v = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + i), x0, v), v = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + i), x1, v);
      v = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + i), x2, v), v = _mm256_fmadd_pd(_mm256_loadu_pd(a3 + i), x3, v);
      _mm256_storeu_pd(y + i, v);
    }
    for (long i = n4; i < n; i++)
      y[i] = std::fma(a3[i], c3, std::fma(a2[i], c2, std::fma(a1[i], c1, std::fma(a0[i], c0, y[i]))));
  }
  for (; j < m; j++) {
    const double *a = A + j * lda, c = sign * x[j];
    const __m256d xv = _mm256_set1_pd(c);
    for (long i = 0; i < n4; i += 4)
      _mm256_storeu_pd(y + i, _mm256_fmadd_pd(_mm256_loadu_pd(a + i), xv, _mm256_loadu_pd(y + i)));
    for (long i = n4; i < n; i++) y[i] = std::fma(a[i], c, y[i]);
  }
}

// x (n) <- L^-1 x for the lower triangle of L (n, n); inv: the reciprocals of its diagonal. Four columns at a time.
inline void trsv_ln(long n, const double *L, long ldl, const double *inv, double *x) {
  for (long j = 0; j < n; j += 4) {
    const long w = std::min(4L, n - j);
    for (long c = 0; c < w; c++) {
      double v = x[j + c];
      for (long d = 0; d < c; d++) v -= L[(j + d) * ldl + j + c] * x[j + d];
      x[j + c] = v * inv[j + c];
    }
    if (j + w < n) axpys(n - j - w, w, L + j * ldl + j + w, ldl, x + j, x + j + w, -1.0);
  }
}

// x (n) <- L^-T x.
inline void trsv_lt(long n, const double *L, long ldl, const double *inv, double *x) {
  for (long end = n; end > 0;) {
    const long j = std::max(end - 4, 0L), w = end - j;
    double r[4] = {0.0, 0.0, 0.0, 0.0};
    if (end < n) dots(n - end, w, L + j * ldl + end, ldl, x + end, r, 0);
    for (long c = w - 1; c >= 0; c--) {
      double v = x[j + c] - r[c];
      for (long d = c + 1; d < w; d++) v -= L[(j + c) * ldl + j + d] * x[j + d];
      x[j + c] = v * inv[j + c];
    }
    end = j;
  }
}

}  // namespace roto::dense
