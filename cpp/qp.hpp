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

  void resize(int T_, int n_) {
    T = T_, n = n_, m = T >= 16 ? (T - 2) / 2 : T, top = std::min(T, m + 2);
    D.resize(size_t(T)), E.resize(size_t(std::max(T - 1, 0))), F.resize(size_t(std::max(T - 2, 0)));
  }

  // The frame of the block d leaves its two neighbours on one side: e and f, its blocks towards them (f a diagonal),
  // become its columns of the factor (f upper triangular), and d1 -= e e', e1 -= f e', d2 -= f f'.
  bool eliminate(Eigen::MatrixXd &d, Eigen::MatrixXd *e, Eigen::MatrixXd *f, Eigen::MatrixXd *d1, Eigen::MatrixXd *e1,
                 Eigen::MatrixXd *d2) const {
    const long N = n;
    if (!dense::potrf_l(N, d.data(), N)) return false;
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
    return eliminate(D[t], e ? &E[t] : nullptr, f ? &F[t] : nullptr, e ? &D[t + 1] : nullptr, f ? &E[t + 1] : nullptr,
                     f ? &D[t + 2] : nullptr);
  }

  // Frame t >= m + 2 leaves the frames before it. The blocks of this half, E[t] from m + 1 and F[t] from m, hold
  // their transposes, so the frame is eliminated as in the forward half; SE collects the transpose of its part of
  // E[m].
  bool backward(int t) {
    return eliminate(D[t], &E[t - 1], &F[t - 2], t - 1 >= m + 2 ? &D[t - 1] : &S1, t - 2 >= m + 1 ? &E[t - 2] : &SE,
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
    auto X = [&](int t) { return Eigen::Map<Eigen::VectorXd>(x + size_t(t) * n, n); };
    auto down = [&](int t) {   // the forward half and the middle, first sweep
      if (t >= 1) X(t).noalias() -= E[t - 1] * X(t - 1);
      if (t >= 2) X(t).noalias() -= F[t - 2] * X(t - 2);
    };
    auto up = [&](int t) {   // the same frames, second sweep
      if (t + 1 < top) X(t).noalias() -= E[t].transpose() * X(t + 1);
      if (t + 2 < top) X(t).noalias() -= F[t].transpose() * X(t + 2);
    };
    auto after = [&](int t) {   // the frames after t in the backward half, whose blocks hold their transposes
      if (t + 1 < T && t + 1 >= m + 2) X(t).noalias() -= E[t] * X(t + 1);
      if (t + 2 < T && t + 2 >= m + 2) X(t).noalias() -= F[t] * X(t + 2);
    };
    auto before = [&](int t) {   // the backward half, second sweep
      X(t).noalias() -= E[t - 1].transpose() * X(t - 1);
      X(t).noalias() -= F[t - 2].transpose() * X(t - 2);
    };
    auto lower = [&](int t) { D[t].triangularView<Eigen::Lower>().solveInPlace(X(t)); };
    auto upper = [&](int t) { D[t].triangularView<Eigen::Lower>().transpose().solveInPlace(X(t)); };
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
  double sec[7] = {0, 0, 0, 0, 0, 0, 0};   // seconds building the reduced systems, factoring them, solving with
                                           // them; setting up, in the residuals, the directions and the steps

  // lam (n) and c (T, n): the second-difference weights and offsets (lam null: none); hinge: the dofs of the
  // velocity rows.
  void solve(const std::vector<QpStage> &st, const Eigen::VectorXd *lam, const RowMat *c,
             const std::vector<int64_t> &hinge, const QpArgs &args, QpOut &out) {
    using Eigen::VectorXd;
    const int T = int(st.size()), n = int(st[0].g.size());
    const int nh = T > 1 && st[0].vlo.size() ? int(hinge.size()) : 0;
    const size_t N = size_t(T) * n, V = size_t(std::max(T - 1, 0)) * nh;
    std::vector<size_t> ho(T + 1, 0), so(T + 1, 0);
    for (int t = 0; t < T; t++)
      ho[t + 1] = ho[t] + st[t].lhard.size() + st[t].lfact.size(), so[t + 1] = so[t] + st[t].lsoft.size();
    const size_t nH = ho[T], nS = so[T];
    const size_t oUb = N, oVlo = 2 * N, oVhi = oVlo + V, oHard = oVhi + V, oSoft = oHard + nH, m1 = oSoft + nS;
    const size_t m = m1 + nS;   // then the rows s >= 0

    double clock = omp_get_wtime();
    auto lap = [&](int k) {
      const double now = omp_get_wtime();
      sec[k] += now - clock, clock = now;
    };
    // ---- the cost: P (block-pentadiagonal: PD, PE and the diagonal blocks lam two frames apart) and q
    const int nt = T >= 16 ? std::max(threads, 1) : 1;   // the threads of the loops over the frames
    const bool smooth = lam && T > 2;
    PD_.resize(size_t(T)), PE_.resize(size_t(std::max(T - 1, 0)));
    VectorXd q(N), b(m1), w(nS);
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
    });

    // ---- rows g(x) = A x - b >= 0: lower box, upper box, lower and upper velocity, hard rows, L1 rows (+ s)
    for (int t = 0; t < T; t++) {
      b.segment(size_t(t) * n, n) = st[t].lx;
      b.segment(oUb + size_t(t) * n, n) = -st[t].ux;
      if (nh && t + 1 < T) b.segment(oVlo + size_t(t) * nh, nh) = st[t].vlo, b.segment(oVhi + size_t(t) * nh, nh) = -st[t].vhi;
      b.segment(oHard + ho[t], st[t].lhard.size()) = st[t].lhard;
      b.segment(oHard + ho[t] + st[t].lhard.size(), st[t].lfact.size()) = st[t].lfact;
      b.segment(oSoft + so[t], st[t].lsoft.size()) = st[t].lsoft;
      w.segment(so[t], st[t].wsoft.size()) = st[t].wsoft;
    }
    scratch_.resize(size_t(nt));
    // per frame and body block of J6: the count, then the columns that are not zero (ascending)
    cols_.clear(), cols_at_.assign(size_t(T), 0);
    long most_rows = 0;
    for (int t = 0; t < T; t++) {
      most_rows = std::max<long>(most_rows, st[t].hard.rows() + st[t].soft.rows());
      cols_at_[size_t(t)] = cols_.size();
      if (n > 64 && st[t].J6.rows()) throw std::invalid_argument("band_qp: rows by body need at most 64 steps a frame");
      for (long b = 0; b < st[t].J6.rows() / 6; b++) {
        const size_t at = cols_.size();
        cols_.push_back(0);
        for (int j = 0; j < n; j++)
          if (!st[t].J6.block(6 * b, j, 6, 1).isZero(0.0)) cols_.push_back(j), cols_[at]++;
      }
    }
    // f(i, k) on the rows [i, i + k) of every row group of frame t; slack: with the rows s >= 0
    auto groups = [&](int t, auto &&f, bool slack) {
      f(size_t(t) * n, size_t(n)), f(oUb + size_t(t) * n, size_t(n));
      if (nh && t + 1 < T) f(oVlo + size_t(t) * nh, size_t(nh)), f(oVhi + size_t(t) * nh, size_t(nh));
      f(oHard + ho[t], ho[t + 1] - ho[t]), f(oSoft + so[t], so[t + 1] - so[t]);
      if (slack) f(m1 + so[t], so[t + 1] - so[t]);
    };
    auto rows = [&](auto f, bool slack) {   // over the frames, on the threads of the solve
      each_frame(T, nt, [&](int t, int) { groups(t, f, slack); });
    };
    auto applyA = [&](const VectorXd &x, VectorXd &y) {   // y (m1) = A x
      each_frame(T, nt, [&](int t, int thread) {
        const auto xt = x.segment(size_t(t) * n, n);
        VectorXd &u6 = scratch_[size_t(thread)].u6;
        y.segment(size_t(t) * n, n) = xt;
        y.segment(oUb + size_t(t) * n, n) = -xt;
        for (int j = 0; j < nh && t + 1 < T; j++) {
          const double d = x[size_t(t + 1) * n + hinge[j]] - x[size_t(t) * n + hinge[j]];
          y[oVlo + size_t(t) * nh + j] = d;
          y[oVhi + size_t(t) * nh + j] = -d;
        }
        if (st[t].hard.rows()) y.segment(oHard + ho[t], st[t].hard.rows()).noalias() = st[t].hard * xt;
        if (const auto k = st[t].fW.rows()) {
          u6.noalias() = st[t].J6 * xt;
          for (long i = 0; i < k; i++)
            y[oHard + ho[t] + st[t].hard.rows() + i] = st[t].fW.row(i).dot(u6.segment<6>(6 * st[t].fb[i]));
        }
        if (st[t].soft.rows()) y.segment(oSoft + so[t], st[t].soft.rows()).noalias() = st[t].soft * xt;
      });
    };
    auto applyAt = [&](const VectorXd &y, VectorXd &x) {   // x (N) += A' y
      each_frame(T, nt, [&](int t, int thread) {
        auto xt = x.segment(size_t(t) * n, n);
        VectorXd &u6 = scratch_[size_t(thread)].u6;
        xt += y.segment(size_t(t) * n, n) - y.segment(oUb + size_t(t) * n, n);
        for (int j = 0; j < nh; j++) {
          if (t >= 1) xt[hinge[j]] += y[oVlo + size_t(t - 1) * nh + j] - y[oVhi + size_t(t - 1) * nh + j];
          if (t + 1 < T) xt[hinge[j]] -= y[oVlo + size_t(t) * nh + j] - y[oVhi + size_t(t) * nh + j];
        }
        if (st[t].hard.rows()) xt.noalias() += st[t].hard.transpose() * y.segment(oHard + ho[t], st[t].hard.rows());
        if (const auto k = st[t].fW.rows()) {
          u6.setZero(st[t].J6.rows());
          for (long i = 0; i < k; i++)
            u6.segment<6>(6 * st[t].fb[i]) += y[oHard + ho[t] + st[t].hard.rows() + i] * st[t].fW.row(i).transpose();
          xt.noalias() += st[t].J6.transpose() * u6;
        }
        if (st[t].soft.rows()) xt.noalias() += st[t].soft.transpose() * y.segment(oSoft + so[t], st[t].soft.rows());
      });
    };
    auto applyP = [&](const VectorXd &x, VectorXd &y) {   // y (N) = P x
      each_frame(T, nt, [&](int t, int) {
        auto yt = y.segment(size_t(t) * n, n);
        yt.noalias() = PD_[t].selfadjointView<Eigen::Lower>() * x.segment(size_t(t) * n, n);
        if (t + 1 < T) yt.noalias() += PE_[t].transpose() * x.segment(size_t(t + 1) * n, n);
        if (t >= 1) yt.noalias() += PE_[t - 1] * x.segment(size_t(t - 1) * n, n);
        if (smooth && t + 2 < T) yt += lam->cwiseProduct(x.segment(size_t(t + 2) * n, n));
        if (smooth && t >= 2) yt += lam->cwiseProduct(x.segment(size_t(t - 2) * n, n));
      });
    };

    // ---- start: x = 0
    VectorXd x = VectorXd::Zero(N), s = VectorXd::Zero(nS), tt(m), z(m), Ax(m1), Px(N), rd(N), rp(m), rs(nS);
    VectorXd dx(N), ds(nS), dt(m), dz(m), Adx(m1), rc(m), e(m), dvec(m), y(m1);
    if (nS) s = (b.segment(oSoft, nS)).cwiseMax(0.0).array() + args.thr0;
    tt.head(m1) = (-b).cwiseMax(args.thr0);
    if (nS) tt.segment(oSoft, nS) = (s - b.segment(oSoft, nS)).cwiseMax(args.thr0), tt.tail(nS) = s;
    z = args.mu0 * tt.cwiseInverse();
    M_.resize(T, n);
    out.status = 1;
    int it = 0;
    for (;; it++) {
      lap(it ? 6 : 3);
      applyA(x, Ax);
      applyP(x, Px);
      rd = Px + q;
      rows([&](size_t i, size_t k) {
        y.segment(i, k) = -z.segment(i, k);
        rp.segment(i, k) = Ax.segment(i, k) - b.segment(i, k) - tt.segment(i, k);
      }, false);
      applyAt(y, rd);
      if (nS) {
        rp.segment(oSoft, nS) += s;
        rp.tail(nS) = s - tt.tail(nS);
        rs = w - z.segment(oSoft, nS) - z.tail(nS);
      }
      const double mu = z.dot(tt) / double(m);
      out.res_stat = std::max(rd.cwiseAbs().maxCoeff(), nS ? rs.cwiseAbs().maxCoeff() : 0.0);
      out.res_ineq = rp.cwiseAbs().maxCoeff();
      out.res_comp = z.cwiseProduct(tt).maxCoeff();
      if (!(out.res_stat == out.res_stat && out.res_ineq == out.res_ineq)) break;   // NaN: the solve failed
      if (out.res_stat <= args.tol_stat && out.res_ineq <= args.tol_ineq && out.res_comp <= args.tol_comp) {
        out.status = 0;
        break;
      }
      if (it >= args.iter_max) break;
      // reduced system M = P + A' diag(d) A
      lap(4);
      rows([&](size_t i, size_t k) { dvec.segment(i, k) = z.segment(i, k).cwiseQuotient(tt.segment(i, k)); }, true);
      each_frame(T, nt, [&](int t, int thread) {
        Scratch &w = scratch_[size_t(thread)];
        Eigen::MatrixXd &Dt = M_.D[t];
        Dt = PD_[t];
        Dt.diagonal() += dvec.segment(size_t(t) * n, n) + dvec.segment(oUb + size_t(t) * n, n);
        for (int j = 0; j < nh; j++) {
          const int64_t i = hinge[j];
          if (t >= 1) Dt(i, i) += dvec[oVlo + size_t(t - 1) * nh + j] + dvec[oVhi + size_t(t - 1) * nh + j];
          if (t + 1 < T) Dt(i, i) += dvec[oVlo + size_t(t) * nh + j] + dvec[oVhi + size_t(t) * nh + j];
        }
        // the rows as the columns of w.rows (n, k), scaled by the root of their weight: Dt += rows rows'
        const long kh = st[t].hard.rows(), ks = st[t].soft.rows();
        if (w.rows.rows() < most_rows || w.rows.cols() != n) w.rows.resize(most_rows, n);
        if (kh) w.rows.topRows(kh) = dvec.segment(oHard + ho[t], kh).cwiseSqrt().asDiagonal() * st[t].hard;
        if (ks) {
          const auto d6 = dvec.segment(oSoft + so[t], ks).array();
          const auto d7 = dvec.segment(m1 + so[t], ks).array();
          w.rows.middleRows(kh, ks) = (d6 * d7 / (d6 + d7)).sqrt().matrix().asDiagonal() * st[t].soft;
        }
        if (kh + ks) dense::syrk_ln(n, kh + ks, w.rows.data(), n, Dt.data(), n, false, true);
        if (const auto k = st[t].fW.rows()) {
          // by body: Dt += J6_b' (sum_i d_i f_i f_i') J6_b on the dofs that move the body
          const long B = st[t].J6.rows() / 6;
          w.S6.assign(size_t(B), Eigen::Matrix<double, 6, 6>::Zero());
          for (long i = 0; i < k; i++) {
            const Eigen::Matrix<double, 6, 1> f = st[t].fW.row(i).transpose();
            w.S6[size_t(st[t].fb[i])].noalias() += (dvec[oHard + ho[t] + kh + i] * f) * f.transpose();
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
      });
      lap(0);
      auto load_e = [&](int t) {
        if (t > M_.m) M_.E[t] = PE_[t].transpose();   // the backward half keeps the transposes
        else M_.E[t] = PE_[t];
        for (int j = 0; j < nh; j++)
          M_.E[t](hinge[j], hinge[j]) -= dvec[oVlo + size_t(t) * nh + j] + dvec[oVhi + size_t(t) * nh + j];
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
      // direction of the complementarity residual rc: dx, ds, dt, dz
      auto direction = [&]() {
        rows([&](size_t i, size_t k) {
          e.segment(i, k) = (rc.segment(i, k) + z.segment(i, k).cwiseProduct(rp.segment(i, k))).cwiseQuotient(tt.segment(i, k));
          if (i < m1) y.segment(i, k) = -e.segment(i, k);
        }, true);
        if (nS) {
          const auto d6 = dvec.segment(oSoft, nS).array(), d7 = dvec.tail(nS).array();
          y.segment(oSoft, nS).array() += d6 * (rs.array() + e.segment(oSoft, nS).array() + e.tail(nS).array())
                                          / (d6 + d7);
        }
        dx = -rd;
        applyAt(y, dx);
        lap(5);
        M_.solve(dx.data(), nt);
        lap(2);
        applyA(dx, Adx);
        if (nS) {
          const auto d6 = dvec.segment(oSoft, nS).array(), d7 = dvec.tail(nS).array();
          ds = -((rs.array() + e.segment(oSoft, nS).array() + e.tail(nS).array()
                  + d6 * Adx.segment(oSoft, nS).array()) / (d6 + d7)).matrix();
          Adx.segment(oSoft, nS) += ds;
          dt.tail(nS) = ds + rp.tail(nS);
        }
        rows([&](size_t i, size_t k) {
          if (i < m1) dt.segment(i, k) = Adx.segment(i, k) + rp.segment(i, k);
          dz.segment(i, k) = -(rc.segment(i, k) + z.segment(i, k).cwiseProduct(dt.segment(i, k))).cwiseQuotient(tt.segment(i, k));
        }, true);
      };
      auto step_length = [&](double tau) {
        auto frame = [&](int t, double &a) {
          groups(t, [&](size_t i0, size_t k) {
            for (size_t i = i0; i < i0 + k; i++) {
              if (dt[i] < 0.0) a = std::min(a, -tau * tt[i] / dt[i]);
              if (dz[i] < 0.0) a = std::min(a, -tau * z[i] / dz[i]);
            }
          }, true);
        };
        double a = 1.0;
        if (nt <= 1) {
          for (int t = 0; t < T; t++) frame(t, a);
          return a;
        }
#pragma omp parallel for schedule(static) num_threads(nt) reduction(min : a)
        for (int t = 0; t < T; t++) frame(t, a);
        return a;
      };
      rows([&](size_t i, size_t k) { rc.segment(i, k) = z.segment(i, k).cwiseProduct(tt.segment(i, k)); }, true);
      direction();
      lap(5);
      const double a_aff = step_length(1.0);
      const double mu_aff = (z + a_aff * dz).dot(tt + a_aff * dt) / double(m);
      const double centre = std::pow(mu_aff / mu, 3.0) * mu;
      rows([&](size_t i, size_t k) {
        rc.segment(i, k) = (z.segment(i, k).array() * tt.segment(i, k).array()
                            + dz.segment(i, k).array() * dt.segment(i, k).array() - centre).matrix();
      }, true);
      direction();
      lap(5);
      const double a = step_length(0.995);
      x += a * dx;
      s += a * ds;
      rows([&](size_t i, size_t k) {
        tt.segment(i, k) += a * dt.segment(i, k);
        z.segment(i, k) += a * dz.segment(i, k);
      }, true);
    }
    lap(4);
    out.iters = it;
    out.x = x, out.zl = z.head(N), out.zu = z.segment(oUb, N), out.zhard = z.segment(oHard, nH);
    if (out.status == 0 && !x.allFinite()) out.status = -1;
  }

 private:
  struct Scratch {
    RowMat rows;
    Eigen::VectorXd u6;
    std::vector<Eigen::Matrix<double, 6, 6>> S6;
  };
  Band M_;
  std::vector<Eigen::MatrixXd> PD_, PE_;
  std::vector<int> cols_;
  std::vector<size_t> cols_at_;
  std::vector<Scratch> scratch_;
};

}  // namespace roto
