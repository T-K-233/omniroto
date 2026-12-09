// roto._core: point kernels of kin and ground (arithmetic in numpy's order, fp.hpp), and the bindings of the other
// sources (bind.hpp).
#include <algorithm>
#include <cmath>

#include "bind.hpp"
#include "fp.hpp"

namespace {

using roto::In, roto::Ints, roto::Out, roto::Stack;
using roto::check_range;
using Boxes = In<-1, 6>;

// kin.point_offsets: R_b p of each point -> (N, 3), einsum "nij,nj->ni" over the body orientations xmat (nbody, 3, 3).
Out point_offsets(Stack xmat, Ints bids, In<-1, 3> local) {
  size_t n = local.shape(0);
  if (bids.shape(0) != n || xmat.shape(1) != 3 || xmat.shape(2) != 3)
    throw nb::value_error("point_offsets: shapes differ");
  check_range(bids.data(), n, xmat.shape(0), "point_offsets: body id out of range");
  Out out = roto::new_array({n, 3});
  for (size_t i = 0; i < n; i++) {
    const double *R = xmat.data() + 9 * bids.data()[i], *p = local.data() + 3 * i;
    for (int a = 0; a < 3; a++) out.data()[3 * i + a] = roto::fp::rowdot(R + 3 * a, p);
  }
  return out;
}

// Signed distance d of the point p to the box b (lo x, y, z, then hi x, y, z; a bound may be infinite) and its unit
// gradient g. The excess of an axis is the larger of lo - p and p - hi. Inside the box or over a face (at most one
// positive excess), d is the largest excess and g the outward normal of its face; over an edge or a corner, d is the
// norm of the positive excesses and g points from the nearest point of the box to p.
void box_distance(const double *p, const double *b, double &d, double *g) {
  double e[3];
  bool up[3];
  int npos = 0, kmax = 0;
  for (int k = 0; k < 3; k++) {
    double below = b[k] - p[k], above = p[k] - b[3 + k];
    up[k] = above >= below;
    e[k] = up[k] ? above : below;
    npos += e[k] > 0.0;
    if (e[k] > e[kmax]) kmax = k;
  }
  g[0] = g[1] = g[2] = 0.0;
  if (npos <= 1) {
    d = e[kmax];
    g[kmax] = up[kmax] ? 1.0 : -1.0;
    return;
  }
  double s = 0.0;
  for (int k = 0; k < 3; k++)
    if (e[k] > 0.0) s = s + e[k] * e[k];
  d = std::sqrt(s);
  for (int k = 0; k < 3; k++)
    if (e[k] > 0.0) g[k] = (up[k] ? e[k] : -e[k]) / d;
}

// ground.distance and ground.normal of points x (n, 3) to the boxes (P, 6) -> (d (n,), g (n, 3)): the least box
// distance and its unit gradient, from the first box on a tie.
nb::tuple ground_distance(Boxes boxes, In<-1, 3> x) {
  size_t n = x.shape(0), P = boxes.shape(0);
  if (!P) throw nb::value_error("ground_distance: no box");
  Out d = roto::new_array({n}), g = roto::new_array({n, 3});
  for (size_t i = 0; i < n; i++) {
    double best = INFINITY, dp, gp[3];
    for (size_t p = 0; p < P; p++) {
      box_distance(x.data() + 3 * i, boxes.data() + 6 * p, dp, gp);
      if (p == 0 || dp < best) {
        best = dp;
        std::copy_n(gp, 3, g.data() + 3 * i);
      }
    }
    d.data()[i] = best;
  }
  return nb::make_tuple(d, g);
}

}  // namespace

NB_MODULE(_core, m) {
  using nb::arg;
  m.def("point_offsets", &point_offsets, arg("xmat"), arg("body_ids"), arg("local"), "kin.point_offsets.");
  m.def("ground_distance", &ground_distance, arg("boxes"), arg("x"), "ground.distance and ground.normal -> (d, g).");
  bind_bvh(m);
  bind_engine(m);
}
