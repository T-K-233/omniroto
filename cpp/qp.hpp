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
#include <vector>

#include <Eigen/Dense>

namespace roto {

using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Symmetric positive definite block-pentadiagonal matrix of T blocks of n: D[t] the block (t, t) (lower triangle),
// E[t] the block (t + 1, t), F[t] the block (t + 2, t). factor() overwrites them with the Cholesky factor.
struct Band {
  int T = 0, n = 0;
  std::vector<Eigen::MatrixXd> D, E, F;

  void resize(int T_, int n_) {
    T = T_, n = n_;
    D.assign(T, Eigen::MatrixXd::Zero(n, n));
    E.assign(std::max(T - 1, 0), Eigen::MatrixXd::Zero(n, n));
    F.assign(std::max(T - 2, 0), Eigen::MatrixXd::Zero(n, n));
  }

  bool factor() {
    for (int t = 0; t < T; t++) {
      Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt(D[t]);
      if (llt.info() != Eigen::Success) return false;
      auto L = D[t].triangularView<Eigen::Lower>();
      if (t + 1 < T) {
        L.transpose().solveInPlace<Eigen::OnTheRight>(E[t]);
        D[t + 1].selfadjointView<Eigen::Lower>().rankUpdate(E[t], -1.0);
      }
      if (t + 2 < T) {
        L.transpose().solveInPlace<Eigen::OnTheRight>(F[t]);
        E[t + 1].noalias() -= F[t] * E[t].transpose();
        D[t + 2].selfadjointView<Eigen::Lower>().rankUpdate(F[t], -1.0);
      }
    }
    return true;
  }

  // x (T n) <- the solution of the factored system with right-hand side x.
  void solve(double *x) const {
    auto X = [&](int t) { return Eigen::Map<Eigen::VectorXd>(x + size_t(t) * n, n); };
    for (int t = 0; t < T; t++) {
      if (t >= 1) X(t).noalias() -= E[t - 1] * X(t - 1);
      if (t >= 2) X(t).noalias() -= F[t - 2] * X(t - 2);
      D[t].triangularView<Eigen::Lower>().solveInPlace(X(t));
    }
    for (int t = T - 1; t >= 0; t--) {
      if (t + 1 < T) X(t).noalias() -= E[t].transpose() * X(t + 1);
      if (t + 2 < T) X(t).noalias() -= F[t].transpose() * X(t + 2);
      D[t].triangularView<Eigen::Lower>().transpose().solveInPlace(X(t));
    }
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

    // ---- the cost: P (block-pentadiagonal) and q
    P_.resize(T, n);
    VectorXd q(N), b(m1), w(nS);
    for (int t = 0; t < T; t++) {
      P_.D[t] = st[t].H;
      q.segment(size_t(t) * n, n) = st[t].g;
    }
    for (int s = 1; lam && s + 1 < T; s++) {   // 0.5 lam (x_{s+1} - 2 x_s + x_{s-1} + c_s)^2
      const VectorXd lc = lam->cwiseProduct(c->row(s).transpose());
      P_.D[s - 1].diagonal() += *lam;
      P_.D[s].diagonal() += 4.0 * *lam;
      P_.D[s + 1].diagonal() += *lam;
      P_.E[s - 1].diagonal() -= 2.0 * *lam;
      P_.E[s].diagonal() -= 2.0 * *lam;
      P_.F[s - 1].diagonal() += *lam;
      q.segment(size_t(s - 1) * n, n) += lc;
      q.segment(size_t(s) * n, n) -= 2.0 * lc;
      q.segment(size_t(s + 1) * n, n) += lc;
    }
    for (int t = 0; t + 1 < T; t++) {   // -grad' a + 0.5 a' diag(curv) a, a = C x_t + D x_{t+1}
      const QpStage &s = st[t];
      if (!s.cgrad.size()) continue;
      const RowMat Cw = s.ccurv.asDiagonal() * s.conC, Dw = s.ccurv.asDiagonal() * s.conD;
      P_.D[t].noalias() += s.conC.transpose() * Cw;
      P_.D[t + 1].noalias() += s.conD.transpose() * Dw;
      P_.E[t].noalias() += s.conD.transpose() * Cw;
      q.segment(size_t(t) * n, n).noalias() -= s.conC.transpose() * s.cgrad;
      q.segment(size_t(t + 1) * n, n).noalias() -= s.conD.transpose() * s.cgrad;
    }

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
    auto applyA = [&](const VectorXd &x, VectorXd &y) {   // y (m1) = A x
      y.segment(0, N) = x;
      y.segment(oUb, N) = -x;
      for (int t = 0; nh && t + 1 < T; t++)
        for (int j = 0; j < nh; j++) {
          const double d = x[size_t(t + 1) * n + hinge[j]] - x[size_t(t) * n + hinge[j]];
          y[oVlo + size_t(t) * nh + j] = d;
          y[oVhi + size_t(t) * nh + j] = -d;
        }
      for (int t = 0; t < T; t++) {
        const auto xt = x.segment(size_t(t) * n, n);
        if (st[t].hard.rows()) y.segment(oHard + ho[t], st[t].hard.rows()).noalias() = st[t].hard * xt;
        if (const auto k = st[t].fW.rows()) {
          u6_.noalias() = st[t].J6 * xt;
          for (long i = 0; i < k; i++)
            y[oHard + ho[t] + st[t].hard.rows() + i] = st[t].fW.row(i).dot(u6_.segment<6>(6 * st[t].fb[i]));
        }
        if (st[t].soft.rows()) y.segment(oSoft + so[t], st[t].soft.rows()).noalias() = st[t].soft * xt;
      }
    };
    auto applyAt = [&](const VectorXd &y, VectorXd &x) {   // x (N) += A' y
      x += y.segment(0, N) - y.segment(oUb, N);
      for (int t = 0; nh && t + 1 < T; t++)
        for (int j = 0; j < nh; j++) {
          const double d = y[oVlo + size_t(t) * nh + j] - y[oVhi + size_t(t) * nh + j];
          x[size_t(t + 1) * n + hinge[j]] += d;
          x[size_t(t) * n + hinge[j]] -= d;
        }
      for (int t = 0; t < T; t++) {
        auto xt = x.segment(size_t(t) * n, n);
        if (st[t].hard.rows()) xt.noalias() += st[t].hard.transpose() * y.segment(oHard + ho[t], st[t].hard.rows());
        if (const auto k = st[t].fW.rows()) {
          u6_.setZero(st[t].J6.rows());
          for (long i = 0; i < k; i++)
            u6_.segment<6>(6 * st[t].fb[i]) += y[oHard + ho[t] + st[t].hard.rows() + i] * st[t].fW.row(i).transpose();
          xt.noalias() += st[t].J6.transpose() * u6_;
        }
        if (st[t].soft.rows()) xt.noalias() += st[t].soft.transpose() * y.segment(oSoft + so[t], st[t].soft.rows());
      }
    };
    auto applyP = [&](const VectorXd &x, VectorXd &y) {   // y (N) = P x
      for (int t = 0; t < T; t++) {
        auto yt = y.segment(size_t(t) * n, n);
        yt.noalias() = P_.D[t].selfadjointView<Eigen::Lower>() * x.segment(size_t(t) * n, n);
        if (t + 1 < T) yt.noalias() += P_.E[t].transpose() * x.segment(size_t(t + 1) * n, n);
        if (t >= 1) yt.noalias() += P_.E[t - 1] * x.segment(size_t(t - 1) * n, n);
        if (t + 2 < T) yt += P_.F[t].diagonal().cwiseProduct(x.segment(size_t(t + 2) * n, n));
        if (t >= 2) yt += P_.F[t - 2].diagonal().cwiseProduct(x.segment(size_t(t - 2) * n, n));
      }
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
      applyA(x, Ax);
      applyP(x, Px);
      rd = Px + q;
      y = -z.head(m1);
      applyAt(y, rd);
      rp.head(m1) = Ax - b - tt.head(m1);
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
      dvec = z.cwiseQuotient(tt);
      for (int t = 0; t < T; t++) {
        M_.D[t] = P_.D[t];
        M_.D[t].diagonal() += dvec.segment(size_t(t) * n, n) + dvec.segment(oUb + size_t(t) * n, n);
        if (t + 1 < T) M_.E[t] = P_.E[t];
        if (t + 2 < T) M_.F[t] = P_.F[t];
      }
      for (int t = 0; nh && t + 1 < T; t++)
        for (int j = 0; j < nh; j++) {
          const int64_t i = hinge[j];
          const double d = dvec[oVlo + size_t(t) * nh + j] + dvec[oVhi + size_t(t) * nh + j];
          M_.D[t](i, i) += d;
          M_.D[t + 1](i, i) += d;
          M_.E[t](i, i) -= d;
        }
      for (int t = 0; t < T; t++) {
        if (const auto k = st[t].hard.rows()) {
          rows_ = dvec.segment(oHard + ho[t], k).cwiseSqrt().asDiagonal() * st[t].hard;
          M_.D[t].selfadjointView<Eigen::Lower>().rankUpdate(rows_.transpose());
        }
        if (const auto k = st[t].fW.rows()) {
          const long B = st[t].J6.rows() / 6;
          S6_.assign(size_t(B), Eigen::Matrix<double, 6, 6>::Zero());
          for (long i = 0; i < k; i++) {
            const Eigen::Matrix<double, 6, 1> w = st[t].fW.row(i).transpose();
            S6_[size_t(st[t].fb[i])].noalias() += (dvec[oHard + ho[t] + st[t].hard.rows() + i] * w) * w.transpose();
          }
          for (long b = 0; b < B; b++) {
            const auto Jb = st[t].J6.middleRows(6 * b, 6);
            T6_.noalias() = S6_[size_t(b)] * Jb;
            M_.D[t].triangularView<Eigen::Lower>() += Jb.transpose() * T6_;
          }
        }
        if (const auto k = st[t].soft.rows()) {
          const auto d6 = dvec.segment(oSoft + so[t], k).array();
          const auto d7 = dvec.segment(m1 + so[t], k).array();
          rows_ = (d6 * d7 / (d6 + d7)).sqrt().matrix().asDiagonal() * st[t].soft;
          M_.D[t].selfadjointView<Eigen::Lower>().rankUpdate(rows_.transpose());
        }
      }
      if (!M_.factor()) {
        out.status = 2;
        break;
      }
      // direction of the complementarity residual rc: dx, ds, dt, dz
      auto direction = [&]() {
        e = (rc + z.cwiseProduct(rp)).cwiseQuotient(tt);
        y = -e.head(m1);
        if (nS) {
          const auto d6 = dvec.segment(oSoft, nS).array(), d7 = dvec.tail(nS).array();
          y.segment(oSoft, nS).array() += d6 * (rs.array() + e.segment(oSoft, nS).array() + e.tail(nS).array())
                                          / (d6 + d7);
        }
        dx = -rd;
        applyAt(y, dx);
        M_.solve(dx.data());
        applyA(dx, Adx);
        if (nS) {
          const auto d6 = dvec.segment(oSoft, nS).array(), d7 = dvec.tail(nS).array();
          ds = -((rs.array() + e.segment(oSoft, nS).array() + e.tail(nS).array()
                  + d6 * Adx.segment(oSoft, nS).array()) / (d6 + d7)).matrix();
          Adx.segment(oSoft, nS) += ds;
          dt.tail(nS) = ds + rp.tail(nS);
        }
        dt.head(m1) = Adx + rp.head(m1);
        dz = -(rc + z.cwiseProduct(dt)).cwiseQuotient(tt);
      };
      auto step_length = [&](double tau) {
        double a = 1.0;
        for (size_t i = 0; i < m; i++) {
          if (dt[i] < 0.0) a = std::min(a, -tau * tt[i] / dt[i]);
          if (dz[i] < 0.0) a = std::min(a, -tau * z[i] / dz[i]);
        }
        return a;
      };
      rc = z.cwiseProduct(tt);
      direction();
      const double a_aff = step_length(1.0);
      const double mu_aff = (z + a_aff * dz).dot(tt + a_aff * dt) / double(m);
      const double sigma = std::pow(mu_aff / mu, 3.0);
      rc = z.cwiseProduct(tt) + dz.cwiseProduct(dt) - VectorXd::Constant(m, sigma * mu);
      direction();
      const double a = step_length(0.995);
      x += a * dx;
      s += a * ds;
      tt += a * dt;
      z += a * dz;
    }
    out.iters = it;
    out.x = x, out.zl = z.head(N), out.zu = z.segment(oUb, N), out.zhard = z.segment(oHard, nH);
    if (out.status == 0 && !x.allFinite()) out.status = -1;
  }

 private:
  Band P_, M_;
  RowMat rows_, T6_;
  Eigen::VectorXd u6_;
  std::vector<Eigen::Matrix<double, 6, 6>> S6_;
};

}  // namespace roto
