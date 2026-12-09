// The step QPs of the solver, solved in the steps themselves: a primal-dual interior-point method (Mehrotra's
// predictor-corrector) on the block-pentadiagonal reduced system of the frames. One frame is a dense QP.
//
//   minimise   sum_t 0.5 x_t' H_t x_t + g_t' x_t
//            + sum_{0<t<T-1} 0.5 |Lam^(1/2) (x_{t+1} - 2 x_t + x_{t-1} + c_t)|^2
//            + sum_{t<T-1} -grad_t' a_t + 0.5 a_t' diag(curv_t) a_t,   a_t = conC_t x_t + conD_t x_{t+1}
//            + sum_t w_t' max(lsoft_t - soft_t x_t, 0)
//   subject to lx_t <= x_t <= ux_t,  vlo_t <= (x_{t+1} - x_t)[hinge] <= vhi_t,  hard_t x_t >= lhard_t
//
// A hard row can also be given by its body: row i = fW_i J6_b, fW_i (6) and J6_b (6, n) the Jacobian of body b = fb_i
// (the ground rows of the samples of a foot are of this kind). These rows enter the reduced system as
// J6_b' (sum_i d_i fW_i' fW_i) J6_b, a 6 x 6 sum per row in place of an n x n one.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <immintrin.h>

#include <Eigen/Dense>
#include <omp.h>

#include "dense.hpp"

namespace roto {

using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// f(t, k) for t in [0, T) on nt threads, k < nt the thread. One thread runs the loop itself: a parallel region of one
// thread still costs a call into the OpenMP runtime, as much as a small frame QP iteration.
template <class Fn>
void each_frame(int T, int nt, Fn &&f) {
  if (nt <= 1) {
    for (int t = 0; t < T; t++) f(t, 0);
    return;
  }
#pragma omp parallel for schedule(static) num_threads(nt)
  for (int t = 0; t < T; t++) f(t, omp_get_thread_num());
}

// a() and b(), on two threads of a team of nt (the team of every other loop, as a smaller one would end the threads
// it leaves out).
template <class A, class B>
void both(int nt, A &&a, B &&b) {
  if (nt <= 1) {
    a(), b();
    return;
  }
#pragma omp parallel sections num_threads(nt)
  {
#pragma omp section
    a();
#pragma omp section
    b();
  }
}

// Symmetric positive definite block-pentadiagonal matrix of T blocks of n: D[t] the block (t, t) (lower triangle),
// E[t] the block (t + 1, t), F[t] the block (t + 2, t), a diagonal one. factor() overwrites them with a Cholesky
// factor that two threads can build and apply: the frames [0, m) are eliminated forward, the frames [m + 2, T)
// backward (the two halves meet only in the frames m and m + 1), then the frames m and m + 1. A short matrix has no
// second half. The caller sets D; factor() asks for each E[t] and F[t] when it first needs it, so that the block is
// still in the cache when it is used.
struct Band {
  int T = 0, n = 0, m = 0, top = 0;   // top: the end of the frames the forward half and the middle cover
  std::vector<Eigen::MatrixXd> D, E, F;
  Eigen::MatrixXd S0, S1, SE;         // what the backward half takes from D[m], D[m + 1] and E[m]
  std::vector<double> inv;            // per frame, the reciprocals of the diagonal of its factor

  void resize(int T_, int n_) {
    T = T_, n = n_, m = T >= 16 ? (T - 2) / 2 : T, top = std::min(T, m + 2);
    D.resize(size_t(T)), E.resize(size_t(std::max(T - 1, 0))), F.resize(size_t(std::max(T - 2, 0)));
    inv.resize(size_t(T) * n);
  }

  // The frame of the block d leaves its two neighbours on one side: e and f, its blocks towards them (f a diagonal),
  // become its columns of the factor (f upper triangular), and d1 -= e e', e1 -= f e', d2 -= f f'.
  bool eliminate(int t, Eigen::MatrixXd *e, Eigen::MatrixXd *f, Eigen::MatrixXd *d1, Eigen::MatrixXd *e1,
                 Eigen::MatrixXd *d2) {
    const long N = n;
    Eigen::MatrixXd &d = D[t];
    if (!dense::potrf_l(N, d.data(), N)) return false;
    for (long j = 0; j < N; j++) inv[size_t(t) * n + j] = 1.0 / d(j, j);
    if (e) {
      dense::trsm_rlt(N, N, d.data(), N, e->data(), N);
      dense::syrk_ln(N, N, e->data(), N, d1->data(), N);
    }
    if (f) {
      dense::trsm_rlt(N, N, d.data(), N, f->data(), N, true);
      dense::gemm_nt(N, N, N, f->data(), N, e->data(), N, e1->data(), N, true);
      dense::syrk_ln(N, N, f->data(), N, d2->data(), N, true);
    }
    return true;
  }

  // Frame t leaves the frames after it, up to top: E[t] and F[t] become its columns of the factor.
  bool forward(int t) {
    const bool e = t + 1 < top, f = t + 2 < top;
    return eliminate(t, e ? &E[t] : nullptr, f ? &F[t] : nullptr, e ? &D[t + 1] : nullptr, f ? &E[t + 1] : nullptr,
                     f ? &D[t + 2] : nullptr);
  }

  // Frame t >= m + 2 leaves the frames before it. The blocks of this half, E[t] from m + 1 and F[t] from m, hold
  // their transposes, so the frame is eliminated as in the forward half; SE collects the transpose of its part of
  // E[m].
  bool backward(int t) {
    return eliminate(t, &E[t - 1], &F[t - 2], t - 1 >= m + 2 ? &D[t - 1] : &S1, t - 2 >= m + 1 ? &E[t - 2] : &SE,
                     t - 2 >= m + 2 ? &D[t - 2] : t - 2 == m + 1 ? &S1 : &S0);
  }

  // load_e(t), load_f(t): set E[t], F[t].
  template <class LoadE, class LoadF>
  bool factor(int threads, LoadE load_e, LoadF load_f) {
    bool ok_a = true, ok_b = true;
    S0.setZero(n, n), S1.setZero(n, n), SE.setZero(n, n);
    const int e_end = std::min(m, T - 2), f_end = std::min(m - 1, T - 3);   // the last blocks of the forward half
    both(m < T ? threads : 1, [&] {
      if (0 <= e_end) load_e(0);
      for (int t = 0; t < m && ok_a; t++) {
        if (t + 1 <= e_end) load_e(t + 1);
        if (t <= f_end) load_f(t);
        ok_a = forward(t);
      }
    }, [&] {
      if (T - 2 >= m + 1) load_e(T - 2);
      for (int t = T - 1; t >= m + 2 && ok_b; t--) {
        load_f(t - 2);
        if (t - 2 >= m + 1) load_e(t - 2);
        ok_b = backward(t);
      }
    });
    if (!ok_a || !ok_b) return false;
    if (m < T) {
      D[m].triangularView<Eigen::Lower>() += S0;
      E[m] += SE.transpose();
      if (m + 1 < T) D[m + 1].triangularView<Eigen::Lower>() += S1;
    }
    for (int t = m; t < top; t++)
      if (!forward(t)) return false;
    return true;
  }

  // x (T n) <- the solution of the factored system with right-hand side x.
  void solve(double *x, int threads) const {
    const long N = n;
    auto X = [&](int t) { return x + size_t(t) * n; };
    auto less = [&](const Eigen::MatrixXd &A, int from, int t) { dense::axpys(N, N, A.data(), N, X(from), X(t), -1.0); };
    auto less_t = [&](const Eigen::MatrixXd &A, int from, int t) { dense::dots(N, N, A.data(), N, X(from), X(t), -1); };
    auto down = [&](int t) {   // the forward half and the middle, first sweep
      if (t >= 1) less(E[t - 1], t - 1, t);
      if (t >= 2) less(F[t - 2], t - 2, t);
    };
    auto up = [&](int t) {   // the same frames, second sweep
      if (t + 1 < top) less_t(E[t], t + 1, t);
      if (t + 2 < top) less_t(F[t], t + 2, t);
    };
    auto after = [&](int t) {   // the frames after t in the backward half, whose blocks hold their transposes
      if (t + 1 < T && t + 1 >= m + 2) less(E[t], t + 1, t);
      if (t + 2 < T && t + 2 >= m + 2) less(F[t], t + 2, t);
    };
    auto before = [&](int t) {   // the backward half, second sweep
      less_t(E[t - 1], t - 1, t);
      less_t(F[t - 2], t - 2, t);
    };
    auto lower = [&](int t) { dense::trsv_ln(N, D[t].data(), N, inv.data() + size_t(t) * n, X(t)); };
    auto upper = [&](int t) { dense::trsv_lt(N, D[t].data(), N, inv.data() + size_t(t) * n, X(t)); };
    const int nt = m < T ? threads : 1;
    both(nt, [&] { for (int t = 0; t < m; t++) down(t), lower(t); },
         [&] { for (int t = T - 1; t >= m + 2; t--) after(t), lower(t); });
    for (int t = m; t < top; t++) down(t), after(t), lower(t);
    for (int t = top - 1; t >= m; t--) up(t), upper(t);
    both(nt, [&] { for (int t = m - 1; t >= 0; t--) up(t), upper(t); },
         [&] { for (int t = m + 2; t < T; t++) before(t), upper(t); });
  }
};

// One frame of a step QP. The contact and velocity fields couple it to the next frame; empty: none. The hard rows
// are the rows of hard, then the rows by body (J6 (6 B, n), fW (rows, 6), fb, lfact).
struct QpStage {
  Eigen::MatrixXd H;
  Eigen::VectorXd g, lx, ux;
  RowMat hard, soft, conC, conD, J6, fW;
  std::vector<int> fb;
  Eigen::VectorXd lhard, lfact, lsoft, wsoft, cgrad, ccurv, vlo, vhi;
};

struct QpOut {
  Eigen::VectorXd x, zl, zu, zhard;   // the step (T n), the multipliers of the box sides and of the hard rows
  int status = 1, iters = 0;          // 0: solved; 1: iteration cap; 2: the reduced system is not positive definite
  double res_stat = 0, res_ineq = 0, res_comp = 0;
};

struct QpArgs {
  double mu0 = 30.0, thr0 = 3e-3;     // start: slacks at least thr0 from their bounds, multipliers mu0 / slack
  double tol_stat = 1e-2, tol_ineq = 1e-7, tol_comp = 1e-6;
  int iter_max = 100;
};

class BandQp {
 public:
  int threads = 1;                 // the threads of a solve
  double sec[7] = {0, 0, 0, 0, 0, 0, 0};   // seconds building the reduced systems (of a clip: in the residuals),
                                           // factoring them, solving with them; setting up, in the residuals, the
                                           // directions; the last is not used

  // lam (n) and c (T, n): the second-difference weights and offsets (lam null: none); hinge: the dofs of the
  // velocity rows.
  void solve(const std::vector<QpStage> &st, const Eigen::VectorXd *lam, const RowMat *c,
             const std::vector<int64_t> &hinge, const QpArgs &args, QpOut &out) {
    using Eigen::VectorXd;
    const int T = int(st.size()), n = int(st[0].g.size());
    const int nh = T > 1 && st[0].vlo.size() ? int(hinge.size()) : 0;
    const size_t N = size_t(T) * n;
    // The rows g(x) = A x - b >= 0 of frame t lie side by side: lower box (n), upper box (n), lower and upper
    // velocity to the next frame (kv each), hard rows (kh), rows by body (kf), L1 rows (ks, + s) and the rows s >= 0
    // (ks). A pass then reads a frame's rows once, from one place.
    struct Lay {
      size_t at;                              // the first row of the frame
      long ub, vl, vh, hd, sf, sk, end;       // from at: the first row of each group but the lower box
      long kv, kh, kf, ks;
    };
    std::vector<size_t> at(T + 1, 0), so(T + 1, 0), ho(T + 1, 0);
    auto lay = [&](int t) {
      Lay L;
      L.at = at[t], L.kv = t + 1 < T ? nh : 0, L.kh = st[t].lhard.size(), L.kf = st[t].lfact.size();
      L.ks = st[t].lsoft.size();
      L.ub = n, L.vl = 2 * n, L.vh = L.vl + L.kv, L.hd = L.vh + L.kv, L.sf = L.hd + L.kh + L.kf, L.sk = L.sf + L.ks;
      L.end = L.sk + L.ks;
      return L;
    };
    long longest = 0;
    for (int t = 0; t < T; t++) {
      const Lay L = lay(t);
      at[t + 1] = at[t] + size_t(L.end), so[t + 1] = so[t] + size_t(L.ks), ho[t + 1] = ho[t] + size_t(L.kh + L.kf);
      longest = std::max(longest, L.end);
    }
    const size_t m = at[T], nS = so[T], nH = ho[T];

    double clock = omp_get_wtime();
    auto lap = [&](int k) {
      const double now = omp_get_wtime();
      sec[k] += now - clock, clock = now;
    };
    // ---- the cost: P (block-pentadiagonal: PD, PE and the diagonal blocks lam two frames apart) and q
    // the threads of the loops over the frames: one per 64 frames (two at least; the factor runs from both ends). A
    // loop over the frames of a step QP takes microseconds per frame, and a larger team, which spans more of the
    // caches the frames' blocks lie in, made the QP of a 321-frame clip 1.8x as slow on 32 threads as on 4.
    const int nt = T >= 16 ? std::max(2, std::min(threads, T / 64)) : 1;
    const bool smooth = lam && T > 2;
    PD_.resize(size_t(T)), PE_.resize(size_t(std::max(T - 1, 0))), pe_dense_.assign(size_t(T), 0);
    VectorXd q(N), b = VectorXd::Zero(m), w(nS);
    each_frame(T, nt, [&](int t, int) {
      Eigen::MatrixXd &Dt = PD_[t];
      auto qt = q.segment(size_t(t) * n, n);
      Dt = st[t].H, qt = st[t].g;
      if (t + 1 < T) PE_[t].setZero(n, n);
      // 0.5 lam (x_{s+1} - 2 x_s + x_{s-1} + c_s)^2 of the frames s = t - 1, t, t + 1 inside the clip
      auto inner = [&](int s) { return smooth && s >= 1 && s + 1 < T; };
      auto lc = [&](int s) { return lam->cwiseProduct(c->row(s).transpose()); };
      if (inner(t - 1)) Dt.diagonal() += *lam, qt += lc(t - 1);
      if (inner(t)) Dt.diagonal() += 4.0 * *lam, qt -= 2.0 * lc(t);
      if (inner(t + 1)) Dt.diagonal() += *lam, qt += lc(t + 1);
      if (inner(t)) PE_[t].diagonal() -= 2.0 * *lam;
      if (inner(t + 1)) PE_[t].diagonal() -= 2.0 * *lam;
      // -grad' a + 0.5 a' diag(curv) a, a = C x_t + D x_{t+1}, of the frames t - 1 and t
      if (t >= 1 && st[t - 1].cgrad.size()) {
        const QpStage &s = st[t - 1];
        Dt.noalias() += s.conD.transpose() * (s.ccurv.asDiagonal() * s.conD);
        qt.noalias() -= s.conD.transpose() * s.cgrad;
      }
      if (t + 1 < T && st[t].cgrad.size()) {
        const QpStage &s = st[t];
        const RowMat Cw = s.ccurv.asDiagonal() * s.conC;
        Dt.noalias() += s.conC.transpose() * Cw;
        PE_[t].noalias() += s.conD.transpose() * Cw;
        qt.noalias() -= s.conC.transpose() * s.cgrad;
      }
      Dt.triangularView<Eigen::StrictlyUpper>() = Dt.transpose();   // from its lower triangle
      if (t + 1 < T) pe_dense_[size_t(t)] = st[t].cgrad.size() > 0;
    });

    // ---- the bounds b of the rows and the weights w of the L1 rows
    for (int t = 0; t < T; t++) {
      const Lay L = lay(t);
      b.segment(L.at, n) = st[t].lx;
      b.segment(L.at + L.ub, n) = -st[t].ux;
      if (L.kv) b.segment(L.at + L.vl, nh) = st[t].vlo, b.segment(L.at + L.vh, nh) = -st[t].vhi;
      b.segment(L.at + L.hd, L.kh) = st[t].lhard;
      b.segment(L.at + L.hd + L.kh, L.kf) = st[t].lfact;
      b.segment(L.at + L.sf, L.ks) = st[t].lsoft;
      w.segment(so[t], L.ks) = st[t].wsoft;
    }
    scratch_.resize(size_t(nt));
    // per frame and body block of J6: the count, then the columns that are not zero (ascending)
    cols_.clear(), cols_at_.assign(size_t(T), 0);
    long most_rows = 0, most_body = 0;
    for (int t = 0; t < T; t++) {
      most_rows = std::max<long>(most_rows, st[t].hard.rows() + st[t].soft.rows());
      most_body = std::max<long>(most_body, st[t].J6.rows());
      cols_at_[size_t(t)] = cols_.size();
      if (n > 64 && st[t].J6.rows()) throw std::invalid_argument("band_qp: rows by body need at most 64 steps a frame");
      for (long b = 0; b < st[t].J6.rows() / 6; b++) {
        const size_t at = cols_.size();
        cols_.push_back(0);
        for (int j = 0; j < n; j++)
          if (!st[t].J6.block(6 * b, j, 6, 1).isZero(0.0)) cols_.push_back(j), cols_[at]++;
      }
    }
    for (Scratch &k : scratch_) {
      k.ax.resize(longest), k.e.resize(longest), k.y.resize(longest), k.u.resize(longest);
      k.p0.resize(2 * nh), k.p1.resize(2 * nh), k.u6.resize(most_body);
    }
    // out (the rows of frame t, from its first; not the velocity rows nor the rows s >= 0) = A_t xt
    auto rows_of = [&](int t, const Lay &L, const double *xt, Scratch &k, double *out) {
      for (int j = 0; j < n; j++) out[j] = xt[j], out[L.ub + j] = -xt[j];
      if (L.kh) dense::dots(n, L.kh, st[t].hard.data(), n, xt, out + L.hd, 0);
      if (L.kf) {
        dense::dots(n, st[t].J6.rows(), st[t].J6.data(), n, xt, k.u6.data(), 0);
        const double *f = st[t].fW.data(), *u6 = k.u6.data();
        const int *fb = st[t].fb.data();
        double *o = out + L.hd + L.kh;
        for (long i = 0; i < L.kf; i++, f += 6) {
          const double *u = u6 + 6 * fb[i];
          o[i] = (f[0] * u[0] + f[1] * u[1] + f[2] * u[2]) + (f[3] * u[3] + f[4] * u[4] + f[5] * u[5]);
        }
      }
      if (L.ks) dense::dots(n, L.ks, st[t].soft.data(), n, xt, out + L.sf, 0);
    };
    // out (n) += A_t' y: y the values of the rows of frame t from its first, yp those of the velocity rows of the
    // frame before (lower, then upper)
    auto columns_of = [&](int t, const Lay &L, const double *y, const double *yp, Scratch &k, double *out) {
      for (int j = 0; j < n; j++) out[j] += y[j] - y[L.ub + j];
      for (int j = 0; j < nh; j++) {
        if (t >= 1) out[hinge[j]] += yp[j] - yp[nh + j];
        if (L.kv) out[hinge[j]] -= y[L.vl + j] - y[L.vh + j];
      }
      if (L.kh) dense::axpys(n, L.kh, st[t].hard.data(), n, y + L.hd, out, 1.0);
      if (L.kf) {
        const long B6 = st[t].J6.rows();
        double *u6 = k.u6.data();
        std::fill_n(u6, B6, 0.0);
        const double *f = st[t].fW.data(), *yf = y + L.hd + L.kh;
        const int *fb = st[t].fb.data();
        for (long i = 0; i < L.kf;) {   // a run of rows of one body, summed in registers
          const int b = fb[i];
          __m256d lo = _mm256_setzero_pd();
          __m128d hi = _mm_setzero_pd();
          for (; i < L.kf && fb[i] == b; i++, f += 6) {
            lo = _mm256_fmadd_pd(_mm256_set1_pd(yf[i]), _mm256_loadu_pd(f), lo);
            hi = _mm_fmadd_pd(_mm_set1_pd(yf[i]), _mm_loadu_pd(f + 4), hi);
          }
          double *u = u6 + 6 * b;
          _mm256_storeu_pd(u, _mm256_add_pd(_mm256_loadu_pd(u), lo)), _mm_storeu_pd(u + 4, _mm_add_pd(_mm_loadu_pd(u + 4), hi));
        }
        dense::axpys(n, B6, st[t].J6.data(), n, u6, out, 1.0);
      }
      if (L.ks) dense::axpys(n, L.ks, st[t].soft.data(), n, y + L.sf, out, 1.0);
    };
    auto fetch = [&](int t) {
      if (t >= T) return;
      auto lines = [](const double *p, long count) {
        for (const char *c = reinterpret_cast<const char *>(p), *end = c + 8 * count; c < end; c += 64)
          _mm_prefetch(c, _MM_HINT_T1);
      };
      lines(st[t].hard.data(), st[t].hard.size()), lines(st[t].J6.data(), st[t].J6.size());
      lines(st[t].fW.data(), st[t].fW.size()), lines(st[t].soft.data(), st[t].soft.size());
    };
    // f(i, d) on the velocity rows of every frame: i the lower row of a hinge (the upper one is kv later), d the
    // hinge's difference of v to the next frame
    auto velocity_rows = [&](const VectorXd &v, auto &&f) {
      if (!nh) return;
      each_frame(T - 1, nt, [&](int t, int) {
        const Lay L = lay(t);
        for (int j = 0; j < nh; j++)
          f(L.at + size_t(L.vl + j), size_t(nh), v[size_t(t + 1) * n + hinge[j]] - v[size_t(t) * n + hinge[j]]);
      });
    };

    // ---- start: x = 0
    VectorXd x = VectorXd::Zero(N), s = VectorXd::Zero(nS), tt(m), z(m), rp = VectorXd::Zero(m), rs(nS), rd(N), r0(N);
    VectorXd dx = VectorXd::Zero(N), ds = VectorXd::Zero(nS), dt = VectorXd::Zero(m), dz = VectorXd::Zero(m), cr(m);
    VectorXd g0(N), g1(N);
    for (int t = 0; t < T; t++) {
      const Lay L = lay(t);
      for (long i = 0; i < L.sk; i++) tt[L.at + i] = std::max(-b[L.at + i], args.thr0);
      for (long k = 0; k < L.ks; k++) {
        const double sk = std::max(b[L.at + L.sf + k], 0.0) + args.thr0;
        s[so[t] + k] = sk, tt[L.at + L.sf + k] = std::max(sk - b[L.at + L.sf + k], args.thr0), tt[L.at + L.sk + k] = sk;
      }
    }
    z = args.mu0 * tt.cwiseInverse();
    M_.resize(T, n);
    out.status = 1;
    struct Part {   // of a frame: sums, largest values and the longest step of its rows
      double zt = 0, rp = 0, comp = -INFINITY, rs = 0, rd = 0, a = 1, s1 = 0, s2 = 0;
    };
    std::vector<Part> part{size_t(T)};
    auto four = [](const double *v) { return (v[0] + v[1]) + (v[2] + v[3]); };
    // the reduced system M = P + A' diag(z / t) A of a frame is built with its residuals: at the last iteration the
    // build is wasted, which costs a clip less than reading the rows of its frames once more every iteration
    const bool eager = T >= 16;
    // the diagonal block of frame t of the reduced system
    auto build = [&](int t, Scratch &w) {
      const Lay L = lay(t);
      const double *zl = z.data() + L.at, *tl = tt.data() + L.at;
      Eigen::MatrixXd &Dt = M_.D[t];
      Dt = PD_[t];
      for (int j = 0; j < n; j++) Dt(j, j) += zl[j] / tl[j] + zl[L.ub + j] / tl[L.ub + j];
      for (int j = 0; j < nh; j++) {
        const int64_t i = hinge[j];
        if (t >= 1) {
          const size_t v = at[t - 1] + size_t(2 * n + j);
          Dt(i, i) += z[v] / tt[v] + z[v + nh] / tt[v + nh];
        }
        if (L.kv) Dt(i, i) += zl[L.vl + j] / tl[L.vl + j] + zl[L.vh + j] / tl[L.vh + j];
      }
      // the rows as the columns of w.rows (n, k), scaled by the root of their weight: Dt += rows rows'
      const long kh = L.kh, ks = L.ks;
      if (w.rows.rows() < most_rows || w.rows.cols() != n) w.rows.resize(most_rows, n);
      for (long i = 0; i < kh; i++) w.rows.row(i) = std::sqrt(zl[L.hd + i] / tl[L.hd + i]) * st[t].hard.row(i);
      for (long i = 0; i < ks; i++) {
        const double d6 = zl[L.sf + i] / tl[L.sf + i], d7 = zl[L.sk + i] / tl[L.sk + i];
        w.rows.row(kh + i) = std::sqrt(d6 * d7 / (d6 + d7)) * st[t].soft.row(i);
      }
      if (kh + ks) dense::syrk_ln(n, kh + ks, w.rows.data(), n, Dt.data(), n, false, true);
      if (const long k = L.kf) {
        // by body: Dt += J6_b' (sum_i d_i f_i f_i') J6_b on the dofs that move the body
        const long B = st[t].J6.rows() / 6;
        w.S6.assign(size_t(B), Eigen::Matrix<double, 6, 6>::Zero());
        const double *f = st[t].fW.data();
        const int *fb = st[t].fb.data();
        for (long i = 0; i < k;) {   // a run of rows of one body, summed in registers
          const int b = fb[i];
          __m256d lo[6];
          __m128d hi[6];
          for (int c = 0; c < 6; c++) lo[c] = _mm256_setzero_pd(), hi[c] = _mm_setzero_pd();
          for (; i < k && fb[i] == b; i++, f += 6) {
            const double d = zl[L.hd + kh + i] / tl[L.hd + kh + i];
            const __m256d fl = _mm256_loadu_pd(f);
            const __m128d fh = _mm_loadu_pd(f + 4);
            for (int c = 0; c < 6; c++) {
              const double dc = d * f[c];
              lo[c] = _mm256_fmadd_pd(_mm256_set1_pd(dc), fl, lo[c]), hi[c] = _mm_fmadd_pd(_mm_set1_pd(dc), fh, hi[c]);
            }
          }
          double *S = w.S6[size_t(b)].data();
          for (int c = 0; c < 6; c++) {
            _mm256_storeu_pd(S + 6 * c, _mm256_add_pd(_mm256_loadu_pd(S + 6 * c), lo[c]));
            _mm_storeu_pd(S + 6 * c + 4, _mm_add_pd(_mm_loadu_pd(S + 6 * c + 4), hi[c]));
          }
        }
        const int *cols = cols_.data() + cols_at_[size_t(t)];
        for (long b = 0; b < B; b++) {
          const int nc = *cols++;
          double jc[6 * 64], tc[6 * 64];
          for (int a = 0; a < nc; a++) {
            Eigen::Map<Eigen::Matrix<double, 6, 1>> col(jc + 6 * a);
            col = st[t].J6.block(6 * b, cols[a], 6, 1);
            Eigen::Map<Eigen::Matrix<double, 6, 1>>(tc + 6 * a).noalias() = w.S6[size_t(b)] * col;
          }
          for (int a = 0; a < nc; a++)
            for (int c = 0; c <= a; c++) {
              double v = 0.0;
              for (int r = 0; r < 6; r++) v += jc[6 * a + r] * tc[6 * c + r];
              Dt(cols[a], cols[c]) += v;
            }
          cols += nc;
        }
      }
    };
    int it = 0;
    double step = 0.0;   // the step of the last direction, taken at the start of the next iteration
    for (;; it++) {
      lap(it ? 5 : 3);
      // ---- the step, the residuals and the right-hand side of the predictor, a frame at a time
      if (it) x += step * dx;
      velocity_rows(x, [&](size_t i, size_t k, double d) {
        for (const size_t r : {i, i + k}) {
          if (it) z[r] += step * dz[r], tt[r] += step * dt[r];
          rp[r] = (r == i ? d : -d) - b[r] - tt[r];
        }
      });
      each_frame(T, nt, [&](int t, int thread) {
        Scratch &k = scratch_[size_t(thread)];
        const Lay L = lay(t);
        const size_t s0 = so[t];
        double *__restrict zl = z.data() + L.at, *__restrict tl = tt.data() + L.at, *__restrict rl = rp.data() + L.at;
        double *__restrict ax = k.ax.data(), *__restrict e = k.e.data(), *__restrict y = k.y.data(), *__restrict u = k.u.data();
        const double *bl = b.data() + L.at;
        if (it) {
          const double *dzl = dz.data() + L.at, *dtl = dt.data() + L.at;
          for (long i = 0; i < L.vl; i++) zl[i] += step * dzl[i], tl[i] += step * dtl[i];
          for (long i = L.hd; i < L.end; i++) zl[i] += step * dzl[i], tl[i] += step * dtl[i];
          for (long i = 0; i < L.ks; i++) s[s0 + i] += step * ds[s0 + i];
        }
        fetch(t + 1);
        rows_of(t, L, x.data() + size_t(t) * n, k, ax);
        for (long i = 0; i < L.vl; i++) rl[i] = ax[i] - bl[i] - tl[i];
        for (long i = L.hd; i < L.sk; i++) rl[i] = ax[i] - bl[i] - tl[i];
        Part &pt = part[size_t(t)];
        pt = Part();
        for (long i = 0; i < L.ks; i++) {
          rl[L.sf + i] += s[s0 + i];
          rl[L.sk + i] = s[s0 + i] - tl[L.sk + i];
          rs[s0 + i] = w[s0 + i] - zl[L.sf + i] - zl[L.sk + i];
          pt.rs = std::max(pt.rs, std::fabs(rs[s0 + i]));
        }
        // e of the predictor, whose complementarity residual is z t; the sums by fours, in the lanes of a vector
        const __m256d sign = _mm256_set1_pd(-0.0);
        __m256d vacc = _mm256_setzero_pd(), vcomp = _mm256_set1_pd(-INFINITY), vrp = _mm256_setzero_pd();
        long i4 = 0;
        for (; i4 + 4 <= L.end; i4 += 4) {
          const __m256d zv = _mm256_loadu_pd(zl + i4), tv = _mm256_loadu_pd(tl + i4), rv = _mm256_loadu_pd(rl + i4);
          const __m256d c = _mm256_mul_pd(zv, tv);
          vacc = _mm256_add_pd(vacc, c), vcomp = _mm256_max_pd(vcomp, c);
          vrp = _mm256_max_pd(vrp, _mm256_andnot_pd(sign, rv));
          const __m256d ev = _mm256_div_pd(_mm256_add_pd(c, _mm256_mul_pd(zv, rv)), tv);
          _mm256_storeu_pd(e + i4, ev), _mm256_storeu_pd(y + i4, _mm256_xor_pd(ev, sign));
          _mm256_storeu_pd(u + i4, _mm256_xor_pd(zv, sign));
        }
        alignas(32) double acc[4], lc[4], lr[4];
        _mm256_store_pd(acc, vacc), _mm256_store_pd(lc, vcomp), _mm256_store_pd(lr, vrp);
        for (int a = 0; a < 4; a++) pt.comp = std::max(pt.comp, lc[a]), pt.rp = std::max(pt.rp, lr[a]);
        for (long i = i4; i < L.end; i++) {
          const double c = zl[i] * tl[i];
          acc[i & 3] += c, pt.comp = std::max(pt.comp, c), pt.rp = std::max(pt.rp, std::fabs(rl[i]));
          e[i] = (c + zl[i] * rl[i]) / tl[i];
          y[i] = -e[i], u[i] = -zl[i];
        }
        pt.zt = four(acc);
        for (long i = 0; i < L.ks; i++) {
          const double d6 = zl[L.sf + i] / tl[L.sf + i], d7 = zl[L.sk + i] / tl[L.sk + i];
          y[L.sf + i] += d6 * (rs[s0 + i] + e[L.sf + i] + e[L.sk + i]) / (d6 + d7);
        }
        if (t >= 1)
          for (int j = 0; j < 2 * nh; j++) {
            const size_t v = at[t - 1] + size_t(2 * n + j);
            k.p0[j] = -z[v], k.p1[j] = -((z[v] * tt[v] + z[v] * rp[v]) / tt[v]);
          }
        // rd = P x + q - A' z and the right-hand side -rd + A' y
        double *rdt = rd.data() + size_t(t) * n, *r0t = r0.data() + size_t(t) * n;
        Eigen::Map<VectorXd> yt(rdt, n);
        const double *xs = x.data() + size_t(t) * n;
        dense::dots(n, n, PD_[t].data(), n, xs, rdt, 0);   // PD is symmetric
        if (t + 1 < T) {
          if (pe_dense_[size_t(t)]) dense::dots(n, n, PE_[t].data(), n, xs + n, rdt, 1);
          else for (int j = 0; j < n; j++) rdt[j] += PE_[t](j, j) * xs[n + j];
        }
        if (t >= 1) {
          if (pe_dense_[size_t(t - 1)]) dense::axpys(n, n, PE_[t - 1].data(), n, xs - n, rdt, 1.0);
          else for (int j = 0; j < n; j++) rdt[j] += PE_[t - 1](j, j) * xs[j - n];
        }
        if (smooth && t + 2 < T) yt += lam->cwiseProduct(x.segment(size_t(t + 2) * n, n));
        if (smooth && t >= 2) yt += lam->cwiseProduct(x.segment(size_t(t - 2) * n, n));
        yt += q.segment(size_t(t) * n, n);
        columns_of(t, L, u, k.p0.data(), k, rdt);
        pt.rd = yt.cwiseAbs().maxCoeff();
        Eigen::Map<VectorXd>(r0t, n) = -yt;
        columns_of(t, L, y, k.p1.data(), k, r0t);
        if (eager) build(t, k);
      });
      double zt = 0.0;
      out.res_stat = 0.0, out.res_ineq = 0.0, out.res_comp = -INFINITY;
      for (const Part &pt : part) {
        zt += pt.zt;
        out.res_stat = std::max(out.res_stat, std::max(pt.rd, pt.rs));
        out.res_ineq = std::max(out.res_ineq, pt.rp), out.res_comp = std::max(out.res_comp, pt.comp);
      }
      const double mu = zt / double(m);
      if (!(out.res_stat == out.res_stat && out.res_ineq == out.res_ineq)) break;   // NaN: the solve failed
      if (out.res_stat <= args.tol_stat && out.res_ineq <= args.tol_ineq && out.res_comp <= args.tol_comp) {
        out.status = 0;
        break;
      }
      if (it >= args.iter_max) break;
      lap(4);
      if (!eager) each_frame(T, nt, [&](int t, int thread) { build(t, scratch_[size_t(thread)]); });
      lap(0);
      auto load_e = [&](int t) {
        if (t > M_.m) M_.E[t] = PE_[t].transpose();   // the backward half keeps the transposes
        else M_.E[t] = PE_[t];
        const size_t v = at[t] + size_t(2 * n);
        for (int j = 0; j < nh; j++) M_.E[t](hinge[j], hinge[j]) -= z[v + j] / tt[v + j] + z[v + nh + j] / tt[v + nh + j];
      };
      auto load_f = [&](int t) {
        M_.F[t].setZero(n, n);
        if (smooth) M_.F[t].diagonal() = *lam;
      };
      if (!M_.factor(nt, load_e, load_f)) {
        out.status = 2;
        break;
      }
      lap(1);
      dx = r0;
      M_.solve(dx.data(), nt);
      lap(2);
      // ---- the predictor's dt and dz, its longest step, and the two parts of the corrector's right-hand side:
      // the corrector's y is the predictor's less u0 - centre u1, u0 = dz dt / t and u1 = 1 / t, and its
      // complementarity residual z t + dz dt - centre
      velocity_rows(dx, [&](size_t i, size_t k, double d) {
        for (const size_t r : {i, i + k}) {
          dt[r] = (r == i ? d : -d) + rp[r];
          dz[r] = -(z[r] * tt[r] + z[r] * dt[r]) / tt[r];
          cr[r] = dz[r] * dt[r];
        }
      });
      // the directions of the rows of a frame but its velocity rows, from the step dx; centre: of the corrector
      auto directions = [&](int t, const Lay &L, Scratch &k, bool corrector, double centre) {
        const size_t s0 = so[t];
        const double *__restrict zl = z.data() + L.at, *__restrict tl = tt.data() + L.at, *__restrict rl = rp.data() + L.at;
        double *__restrict dzl = dz.data() + L.at, *__restrict dtl = dt.data() + L.at, *__restrict ax = k.ax.data();
        const double *__restrict crl = cr.data() + L.at;
        auto rc = [&](long i) { return corrector ? zl[i] * tl[i] + crl[i] - centre : zl[i] * tl[i]; };
        fetch(t + 1);
        rows_of(t, L, dx.data() + size_t(t) * n, k, ax);
        for (long i = 0; i < L.ks; i++) {
          const long i6 = L.sf + i, i7 = L.sk + i;
          const double d6 = zl[i6] / tl[i6], d7 = zl[i7] / tl[i7];
          const double e6 = (rc(i6) + zl[i6] * rl[i6]) / tl[i6], e7 = (rc(i7) + zl[i7] * rl[i7]) / tl[i7];
          const double d = -((rs[s0 + i] + e6 + e7 + d6 * ax[i6]) / (d6 + d7));
          if (corrector) ds[s0 + i] = d;
          ax[i6] += d, dtl[i7] = d + rl[i7];
        }
        for (long i = 0; i < L.vl; i++) dtl[i] = ax[i] + rl[i];
        for (long i = L.hd; i < L.sk; i++) dtl[i] = ax[i] + rl[i];
        for (long i = 0; i < L.vl; i++) dzl[i] = -(rc(i) + zl[i] * dtl[i]) / tl[i];
        for (long i = L.hd; i < L.end; i++) dzl[i] = -(rc(i) + zl[i] * dtl[i]) / tl[i];
      };
      each_frame(T, nt, [&](int t, int thread) {
        Scratch &k = scratch_[size_t(thread)];
        const Lay L = lay(t);
        directions(t, L, k, false, 0.0);
        const double *__restrict zl = z.data() + L.at, *__restrict tl = tt.data() + L.at;
        const double *__restrict dzl = dz.data() + L.at, *__restrict dtl = dt.data() + L.at;
        double *__restrict crl = cr.data() + L.at, *__restrict u0 = k.y.data(), *__restrict u1 = k.u.data();
        Part &pt = part[size_t(t)];
        const __m256d sign = _mm256_set1_pd(-0.0), zero = _mm256_setzero_pd(), one = _mm256_set1_pd(1.0);
        __m256d va = one, v1 = zero, v2 = zero;
        long i4 = 0;
        for (; i4 + 4 <= L.end; i4 += 4) {
          const __m256d zv = _mm256_loadu_pd(zl + i4), tv = _mm256_loadu_pd(tl + i4);
          const __m256d dzv = _mm256_loadu_pd(dzl + i4), dtv = _mm256_loadu_pd(dtl + i4);
          // the step to the bound of a row that moves towards it, 1 for the others
          va = _mm256_min_pd(va, _mm256_blendv_pd(one, _mm256_div_pd(_mm256_xor_pd(tv, sign), dtv),
                                                  _mm256_cmp_pd(dtv, zero, _CMP_LT_OQ)));
          va = _mm256_min_pd(va, _mm256_blendv_pd(one, _mm256_div_pd(_mm256_xor_pd(zv, sign), dzv),
                                                  _mm256_cmp_pd(dzv, zero, _CMP_LT_OQ)));
          const __m256d c = _mm256_mul_pd(dzv, dtv);
          v1 = _mm256_add_pd(v1, _mm256_add_pd(_mm256_mul_pd(zv, dtv), _mm256_mul_pd(dzv, tv)));
          v2 = _mm256_add_pd(v2, c);
          _mm256_storeu_pd(crl + i4, c), _mm256_storeu_pd(u0 + i4, _mm256_div_pd(c, tv));
          _mm256_storeu_pd(u1 + i4, _mm256_div_pd(one, tv));
        }
        alignas(32) double la[4], a1[4], a2[4];
        _mm256_store_pd(la, va), _mm256_store_pd(a1, v1), _mm256_store_pd(a2, v2);
        double a = std::min(std::min(la[0], la[1]), std::min(la[2], la[3]));
        for (long i = i4; i < L.end; i++) {
          if (dtl[i] < 0.0) a = std::min(a, -tl[i] / dtl[i]);
          if (dzl[i] < 0.0) a = std::min(a, -zl[i] / dzl[i]);
          const double c = dzl[i] * dtl[i];
          a1[i & 3] += zl[i] * dtl[i] + dzl[i] * tl[i], a2[i & 3] += c;
          crl[i] = c, u0[i] = c / tl[i], u1[i] = 1.0 / tl[i];
        }
        pt.a = a, pt.s1 = four(a1), pt.s2 = four(a2);
        for (long i = 0; i < L.ks; i++) {
          const long i6 = L.sf + i, i7 = L.sk + i;
          const double d6 = zl[i6] / tl[i6], d7 = zl[i7] / tl[i7];
          u0[i6] -= d6 * (u0[i6] + u0[i7]) / (d6 + d7), u1[i6] -= d6 * (u1[i6] + u1[i7]) / (d6 + d7);
        }
        if (t >= 1)
          for (int j = 0; j < 2 * nh; j++) {
            const size_t v = at[t - 1] + size_t(2 * n + j);
            k.p0[j] = cr[v] / tt[v], k.p1[j] = 1.0 / tt[v];
          }
        double *g0t = g0.data() + size_t(t) * n, *g1t = g1.data() + size_t(t) * n;
        std::fill_n(g0t, n, 0.0), std::fill_n(g1t, n, 0.0);
        columns_of(t, L, u0, k.p0.data(), k, g0t);
        columns_of(t, L, u1, k.p1.data(), k, g1t);
      });
      double a_aff = 1.0, s1 = 0.0, s2 = 0.0;
      for (const Part &pt : part) a_aff = std::min(a_aff, pt.a), s1 += pt.s1, s2 += pt.s2;
      const double mu_aff = std::max((zt + a_aff * s1 + a_aff * a_aff * s2) / double(m), 0.0);   // (z + a dz)' (t + a dt) / m
      const double centre = std::pow(mu_aff / mu, 3.0) * mu;
      dx = r0 - g0 + centre * g1;
      lap(5);
      M_.solve(dx.data(), nt);
      lap(2);
      // ---- the corrector's directions and the step
      velocity_rows(dx, [&](size_t i, size_t k, double d) {
        for (const size_t r : {i, i + k}) {
          dt[r] = (r == i ? d : -d) + rp[r];
          dz[r] = -((z[r] * tt[r] + cr[r] - centre) + z[r] * dt[r]) / tt[r];
        }
      });
      each_frame(T, nt, [&](int t, int thread) {
        const Lay L = lay(t);
        directions(t, L, scratch_[size_t(thread)], true, centre);
        const double *zl = z.data() + L.at, *tl = tt.data() + L.at, *dzl = dz.data() + L.at, *dtl = dt.data() + L.at;
        const __m256d zero = _mm256_setzero_pd(), one = _mm256_set1_pd(1.0), back = _mm256_set1_pd(-0.995);
        __m256d va = one;
        long i4 = 0;
        for (; i4 + 4 <= L.end; i4 += 4) {
          const __m256d dzv = _mm256_loadu_pd(dzl + i4), dtv = _mm256_loadu_pd(dtl + i4);
          va = _mm256_min_pd(va, _mm256_blendv_pd(one, _mm256_div_pd(_mm256_mul_pd(back, _mm256_loadu_pd(tl + i4)), dtv),
                                                  _mm256_cmp_pd(dtv, zero, _CMP_LT_OQ)));
          va = _mm256_min_pd(va, _mm256_blendv_pd(one, _mm256_div_pd(_mm256_mul_pd(back, _mm256_loadu_pd(zl + i4)), dzv),
                                                  _mm256_cmp_pd(dzv, zero, _CMP_LT_OQ)));
        }
        alignas(32) double la[4];
        _mm256_store_pd(la, va);
        double a = std::min(std::min(la[0], la[1]), std::min(la[2], la[3]));
        for (long i = i4; i < L.end; i++) {
          if (dtl[i] < 0.0) a = std::min(a, -0.995 * tl[i] / dtl[i]);
          if (dzl[i] < 0.0) a = std::min(a, -0.995 * zl[i] / dzl[i]);
        }
        part[size_t(t)].a = a;
      });
      step = 1.0;
      for (const Part &pt : part) step = std::min(step, pt.a);
    }
    lap(4);
    out.iters = it;
    out.x = x, out.zl.resize(N), out.zu.resize(N), out.zhard.resize(nH);
    for (int t = 0; t < T; t++) {
      const Lay L = lay(t);
      out.zl.segment(size_t(t) * n, n) = z.segment(L.at, n), out.zu.segment(size_t(t) * n, n) = z.segment(L.at + L.ub, n);
      out.zhard.segment(ho[t], L.kh + L.kf) = z.segment(L.at + L.hd, L.kh + L.kf);
    }
    if (out.status == 0 && !x.allFinite()) out.status = -1;
  }


 private:
  struct Scratch {
    RowMat rows;
    Eigen::VectorXd u6, ax, e, y, u, p0, p1;   // of a frame: body moves; row values; values of the velocity rows before
    std::vector<Eigen::Matrix<double, 6, 6>> S6;
  };
  Band M_;
  std::vector<Eigen::MatrixXd> PD_, PE_;   // PD whole; PE a diagonal where pe_dense_ is 0
  std::vector<char> pe_dense_;
  std::vector<int> cols_;
  std::vector<size_t> cols_at_;
  std::vector<Scratch> scratch_;
};

}  // namespace roto
