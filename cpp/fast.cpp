// roto._fast: the trajectory step QP solved in the steps themselves (BandQp), a primal-dual interior-point method on
// the block-pentadiagonal reduced system.
#include <algorithm>
#include <cmath>
#include <vector>

#include <Eigen/Dense>
#include <nanobind/stl/vector.h>

#include "bind.hpp"

namespace {

using Eigen::Map;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using MapMat = Map<const RowMat>;
using MapVec = Map<const VectorXd>;
using roto::In;
using roto::Ints;

// Symmetric positive definite block-pentadiagonal matrix of T blocks of n: D[t] the block (t, t) (lower triangle),
// E[t] the block (t + 1, t), F[t] the block (t + 2, t). factor() overwrites them with the Cholesky factor.
struct Band {
  int T = 0, n = 0;
  std::vector<MatrixXd> D, E, F;

  void resize(int T_, int n_) {
    T = T_, n = n_;
    D.assign(T, MatrixXd::Zero(n, n));
    E.assign(std::max(T - 1, 0), MatrixXd::Zero(n, n));
    F.assign(std::max(T - 2, 0), MatrixXd::Zero(n, n));
  }

  bool factor() {
    for (int t = 0; t < T; t++) {
      Eigen::LLT<Eigen::Ref<MatrixXd>> llt(D[t]);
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
    auto X = [&](int t) { return Map<VectorXd>(x + size_t(t) * n, n); };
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

// The step QP over x_t = dq_t (ocp.py): stage costs, second differences, the contact model, box, velocity rows, hard
// rows and L1 rows.
class BandQp {
 public:
  // Solves the QP -> (x (T, n), status, iterations, multipliers of the lower and upper box (T, n), residuals).
  // status 0: solved; 1: iteration cap; 2: the reduced system is not positive definite.
  nb::tuple solve(In<-1, -1, -1> H, In<-1, -1> g, In<-1> lam, In<-1, -1> c, In<-1, -1> lx, In<-1, -1> ux, Ints hinge,
                  In<-1, -1> vlo, In<-1, -1> vhi, Ints con_off, In<-1, -1> conC, In<-1, -1> conD, In<-1> con_grad,
                  In<-1> con_curv, Ints hard_off, In<-1, -1> hardC, In<-1> hardl, Ints soft_off, In<-1, -1> softC,
                  In<-1> softl, In<-1> softw, double mu0, double thr0, double tol_stat, double tol_ineq,
                  double tol_comp, int iter_max) {
    const int T = int(H.shape(0)), n = int(H.shape(1)), nh = int(hinge.shape(0));
    const size_t N = size_t(T) * n, V = size_t(std::max(T - 1, 0)) * nh;
    const size_t nH = hardl.shape(0), nS = softl.shape(0);
    const size_t oUb = N, oVlo = 2 * N, oVhi = oVlo + V, oHard = oVhi + V, oSoft = oHard + nH, m1 = oSoft + nS;
    const size_t m = m1 + nS;   // then the rows s >= 0
    MapVec lamv(lam.data(), n);
    auto Hc = [&](int t) { return MapMat(hardC.data() + size_t(hard_off.data()[t]) * n,
                                         hard_off.data()[t + 1] - hard_off.data()[t], n); };
    auto Sc = [&](int t) { return MapMat(softC.data() + size_t(soft_off.data()[t]) * n,
                                         soft_off.data()[t + 1] - soft_off.data()[t], n); };

    // ---- the cost: P (block-pentadiagonal) and q
    P_.resize(T, n);
    VectorXd q = MapVec(g.data(), N);
    for (int t = 0; t < T; t++) P_.D[t] = MapMat(H.data() + size_t(t) * n * n, n, n);
    for (int s = 1; s + 1 < T; s++) {   // 0.5 lam (x_{s+1} - 2 x_s + x_{s-1} + c_s)^2
      MapVec cs(c.data() + size_t(s) * n, n);
      P_.D[s - 1].diagonal() += lamv;
      P_.D[s].diagonal() += 4.0 * lamv;
      P_.D[s + 1].diagonal() += lamv;
      P_.E[s - 1].diagonal() -= 2.0 * lamv;
      P_.E[s].diagonal() -= 2.0 * lamv;
      P_.F[s - 1].diagonal() += lamv;
      q.segment(size_t(s - 1) * n, n) += lamv.cwiseProduct(cs);
      q.segment(size_t(s) * n, n) -= 2.0 * lamv.cwiseProduct(cs);
      q.segment(size_t(s + 1) * n, n) += lamv.cwiseProduct(cs);
    }
    for (int t = 0; t + 1 < T; t++) {   // -grad' a + 0.5 a' diag(curv) a, a = C x_t + D x_{t+1}
      const int64_t o = con_off.data()[t], k = con_off.data()[t + 1] - o;
      if (!k) continue;
      MapMat C(conC.data() + size_t(o) * n, k, n), D(conD.data() + size_t(o) * n, k, n);
      MapVec gr(con_grad.data() + o, k), cu(con_curv.data() + o, k);
      MatrixXd Cw = cu.asDiagonal() * C, Dw = cu.asDiagonal() * D;
      P_.D[t].noalias() += C.transpose() * Cw;
      P_.D[t + 1].noalias() += D.transpose() * Dw;
      P_.E[t].noalias() += D.transpose() * Cw;
      q.segment(size_t(t) * n, n).noalias() -= C.transpose() * gr;
      q.segment(size_t(t + 1) * n, n).noalias() -= D.transpose() * gr;
    }

    // ---- rows g(x) = A x - b >= 0: lower box, upper box, lower and upper velocity, hard rows, L1 rows (+ s)
    VectorXd b(m1);
    b.segment(0, N) = MapVec(lx.data(), N);
    b.segment(oUb, N) = -MapVec(ux.data(), N);
    if (V) b.segment(oVlo, V) = MapVec(vlo.data(), V), b.segment(oVhi, V) = -MapVec(vhi.data(), V);
    if (nH) b.segment(oHard, nH) = MapVec(hardl.data(), nH);
    if (nS) b.segment(oSoft, nS) = MapVec(softl.data(), nS);
    MapVec w(softw.data(), nS);
    auto applyA = [&](const VectorXd &x, VectorXd &y) {   // y (m1) = A x
      y.segment(0, N) = x;
      y.segment(oUb, N) = -x;
      for (int t = 0; t + 1 < T; t++)
        for (int j = 0; j < nh; j++) {
          const int64_t i = hinge.data()[j];
          const double d = x[size_t(t + 1) * n + i] - x[size_t(t) * n + i];
          y[oVlo + size_t(t) * nh + j] = d;
          y[oVhi + size_t(t) * nh + j] = -d;
        }
      for (int t = 0; t < T; t++) {
        const auto xt = x.segment(size_t(t) * n, n);
        if (Hc(t).rows()) y.segment(oHard + hard_off.data()[t], Hc(t).rows()).noalias() = Hc(t) * xt;
        if (Sc(t).rows()) y.segment(oSoft + soft_off.data()[t], Sc(t).rows()).noalias() = Sc(t) * xt;
      }
    };
    auto applyAt = [&](const VectorXd &y, VectorXd &x) {   // x (N) += A' y
      x += y.segment(0, N) - y.segment(oUb, N);
      for (int t = 0; t + 1 < T; t++)
        for (int j = 0; j < nh; j++) {
          const int64_t i = hinge.data()[j];
          const double d = y[oVlo + size_t(t) * nh + j] - y[oVhi + size_t(t) * nh + j];
          x[size_t(t + 1) * n + i] += d;
          x[size_t(t) * n + i] -= d;
        }
      for (int t = 0; t < T; t++) {
        auto xt = x.segment(size_t(t) * n, n);
        if (Hc(t).rows()) xt.noalias() += Hc(t).transpose() * y.segment(oHard + hard_off.data()[t], Hc(t).rows());
        if (Sc(t).rows()) xt.noalias() += Sc(t).transpose() * y.segment(oSoft + soft_off.data()[t], Sc(t).rows());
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

    // ---- start: x = 0, slacks at least thr0 from their bounds, multipliers mu0 / slack
    VectorXd x = VectorXd::Zero(N), s = VectorXd::Zero(nS), tt(m), z(m), Ax(m1), Px(N), rd(N), rp(m), rs(nS);
    VectorXd dx(N), ds(nS), dt(m), dz(m), Adx(m1), rc(m), e(m), dta(m), dza(m), dvec(m), y(m1);
    if (nS) s = (b.segment(oSoft, nS)).cwiseMax(0.0).array() + thr0;
    tt.head(m1) = (-b).cwiseMax(thr0);
    if (nS) tt.segment(oSoft, nS) = (s - b.segment(oSoft, nS)).cwiseMax(thr0), tt.tail(nS) = s;
    z = mu0 * tt.cwiseInverse();
    M_.resize(T, n);
    int status = 1, it = 0;
    double res_stat = 0.0, res_ineq = 0.0, res_comp = 0.0, mu = 0.0;
    for (;; it++) {
      // residuals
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
      mu = z.dot(tt) / double(m);
      res_stat = std::max(rd.cwiseAbs().maxCoeff(), nS ? rs.cwiseAbs().maxCoeff() : 0.0);
      res_ineq = rp.cwiseAbs().maxCoeff();
      res_comp = z.cwiseProduct(tt).maxCoeff();
      if (res_stat <= tol_stat && res_ineq <= tol_ineq && res_comp <= tol_comp) {
        status = 0;
        break;
      }
      if (it >= iter_max) break;
      // reduced system M = P + A' diag(d) A
      dvec = z.cwiseQuotient(tt);
      for (int t = 0; t < T; t++) {
        M_.D[t] = P_.D[t];
        M_.D[t].diagonal() += dvec.segment(size_t(t) * n, n) + dvec.segment(oUb + size_t(t) * n, n);
        if (t + 1 < T) M_.E[t] = P_.E[t];
        if (t + 2 < T) M_.F[t] = P_.F[t];
      }
      for (int t = 0; t + 1 < T; t++)
        for (int j = 0; j < nh; j++) {
          const int64_t i = hinge.data()[j];
          const double d = dvec[oVlo + size_t(t) * nh + j] + dvec[oVhi + size_t(t) * nh + j];
          M_.D[t](i, i) += d;
          M_.D[t + 1](i, i) += d;
          M_.E[t](i, i) -= d;
        }
      for (int t = 0; t < T; t++) {
        if (const auto k = Hc(t).rows()) {
          rows_ = dvec.segment(oHard + hard_off.data()[t], k).cwiseSqrt().asDiagonal() * Hc(t);
          M_.D[t].selfadjointView<Eigen::Lower>().rankUpdate(rows_.transpose());
        }
        if (const auto k = Sc(t).rows()) {
          const auto d6 = dvec.segment(oSoft + soft_off.data()[t], k).array();
          const auto d7 = dvec.segment(m1 + soft_off.data()[t], k).array();
          rows_ = (d6 * d7 / (d6 + d7)).sqrt().matrix().asDiagonal() * Sc(t);
          M_.D[t].selfadjointView<Eigen::Lower>().rankUpdate(rows_.transpose());
        }
      }
      if (!M_.factor()) {
        status = 2;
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
    roto::Out xo = roto::new_array({size_t(T), size_t(n)}), zl = roto::new_array({size_t(T), size_t(n)}),
              zu = roto::new_array({size_t(T), size_t(n)});
    std::copy_n(x.data(), N, xo.data());
    std::copy_n(z.data(), N, zl.data());
    std::copy_n(z.data() + oUb, N, zu.data());
    return nb::make_tuple(xo, status, it, zl, zu, nb::make_tuple(res_stat, res_ineq, res_comp, mu));
  }

 private:
  Band P_, M_;
  RowMat rows_;
};

}  // namespace

void bind_engine(nb::module_ &m);   // engine.cpp

NB_MODULE(_fast, m) {
  nb::class_<BandQp>(m, "BandQp").def(nb::init<>()).def("solve", &BandQp::solve);
  bind_engine(m);
}
