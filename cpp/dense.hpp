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

}  // namespace roto::dense
