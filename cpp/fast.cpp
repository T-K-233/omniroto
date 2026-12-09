// roto._fast: the step QPs (qp.hpp) and the hull distance (hull.hpp) for Python, and the engine (engine.cpp).
#include <algorithm>
#include <vector>

#include "bind.hpp"
#include "hull.hpp"
#include "qp.hpp"

namespace {

using Eigen::Map;
using Eigen::VectorXd;
using roto::In;
using roto::Ints;
using roto::RowMat;

// roto::BandQp::solve of T stages of n steps from stacked arrays: H (T, n, n), g, lx, ux (T, n); lam (n) and c
// (T, n), the second differences (T = 1: unused); hinge, the dofs of the velocity rows vlo, vhi (T - 1, hinges); the
// contact rows conC, conD (rows, n), con_grad, con_curv of stage t at con_off[t] .. con_off[t + 1], the hard rows and
// the L1 rows likewise -> (x (T, n), status, iterations, multipliers of the lower and upper box sides (T, n) and of
// the hard rows, (stationarity, inequality and complementarity residuals)).
nb::tuple band_qp(In<-1, -1, -1> H, In<-1, -1> g, In<-1> lam, In<-1, -1> c, In<-1, -1> lx, In<-1, -1> ux, Ints hinge,
                  In<-1, -1> vlo, In<-1, -1> vhi, Ints con_off, In<-1, -1> conC, In<-1, -1> conD, In<-1> con_grad,
                  In<-1> con_curv, Ints hard_off, In<-1, -1> hardC, In<-1> hardl, Ints soft_off, In<-1, -1> softC,
                  In<-1> softl, In<-1> softw) {
  const long T = long(H.shape(0)), n = long(H.shape(1)), nh = long(hinge.shape(0));
  std::vector<roto::QpStage> st{size_t(T)};
  auto rows = [&](const double *p, const int64_t *off, long t) {
    return Map<const RowMat>(p + off[t] * n, off[t + 1] - off[t], n);
  };
  auto seg = [&](const double *p, const int64_t *off, long t) {
    return Map<const VectorXd>(p + off[t], off[t + 1] - off[t]);
  };
  for (long t = 0; t < T; t++) {
    roto::QpStage &s = st[size_t(t)];
    s.H = Map<const RowMat>(H.data() + t * n * n, n, n);
    s.g = Map<const VectorXd>(g.data() + t * n, n);
    s.lx = Map<const VectorXd>(lx.data() + t * n, n), s.ux = Map<const VectorXd>(ux.data() + t * n, n);
    s.hard = rows(hardC.data(), hard_off.data(), t), s.lhard = seg(hardl.data(), hard_off.data(), t);
    s.soft = rows(softC.data(), soft_off.data(), t), s.lsoft = seg(softl.data(), soft_off.data(), t);
    s.wsoft = seg(softw.data(), soft_off.data(), t);
    if (t + 1 == T) continue;
    s.conC = rows(conC.data(), con_off.data(), t), s.conD = rows(conD.data(), con_off.data(), t);
    s.cgrad = seg(con_grad.data(), con_off.data(), t), s.ccurv = seg(con_curv.data(), con_off.data(), t);
    if (nh) s.vlo = Map<const VectorXd>(vlo.data() + t * nh, nh), s.vhi = Map<const VectorXd>(vhi.data() + t * nh, nh);
  }
  const VectorXd lamv = Map<const VectorXd>(lam.data(), long(lam.shape(0)));
  const RowMat cm = Map<const RowMat>(c.data(), long(c.shape(0)), long(c.shape(1)));
  roto::QpOut out;
  {
    nb::gil_scoped_release release;
    roto::BandQp().solve(st, T > 2 ? &lamv : nullptr, T > 2 ? &cm : nullptr,
                         std::vector<int64_t>(hinge.data(), hinge.data() + nh), roto::QpArgs(), out);
  }
  auto arr = [](const VectorXd &v, std::initializer_list<size_t> shape) {
    roto::Out a = roto::new_array(shape);
    std::copy_n(v.data(), v.size(), a.data());
    return a;
  };
  const size_t N = size_t(T), nn = size_t(n);
  return nb::make_tuple(arr(out.x, {N, nn}), out.status, out.iters, arr(out.zl, {N, nn}), arr(out.zu, {N, nn}),
                        arr(out.zhard, {size_t(out.zhard.size())}),
                        nb::make_tuple(out.res_stat, out.res_ineq, out.res_comp));
}

// hull.Hull.signed_distance of the points x (n, 3) to the hull of the faces nrm (F, 3), off (F), tri (F, 3, 3) ->
// (distance (n), normal (n, 3)), on `threads` threads (roto::HullTree::distance).
nb::tuple hull_distance(In<-1, 3> x, double far, In<-1, 3> nrm, In<-1> off, In<-1, 3, 3> tri, int threads) {
  const size_t n = x.shape(0), F = nrm.shape(0);
  if (!F || off.shape(0) != F || tri.shape(0) != F) throw nb::value_error("hull_distance: the face arrays differ in length");
  const roto::HullTree tree(std::vector<double>(nrm.data(), nrm.data() + 3 * F), std::vector<double>(off.data(), off.data() + F),
                            std::vector<double>(tri.data(), tri.data() + 9 * F));
  roto::Out dist = roto::new_array({n}), normal = roto::new_array({n, size_t(3)});
  const double *xs = x.data();
  double *ds = dist.data(), *ns = normal.data();
  {
    nb::gil_scoped_release release;
#pragma omp parallel for schedule(static, 256) num_threads(std::max(threads, 1)) if (threads > 1 && n > 4096)
    for (size_t i = 0; i < n; i++) ds[i] = tree.distance(xs + 3 * i, ns + 3 * i, far);
  }
  return nb::make_tuple(dist, normal);
}

}  // namespace

void bind_engine(nb::module_ &m);   // engine.cpp

NB_MODULE(_fast, m) {
  m.def("hull_distance", &hull_distance, nb::arg("x"), nb::arg("far"), nb::arg("nrm"), nb::arg("off"), nb::arg("tri"),
        nb::arg("threads") = 1, "hull.Hull.signed_distance -> (dist (n,), normal (n, 3)).");
  m.def("band_qp", &band_qp);
  bind_engine(m);
}
