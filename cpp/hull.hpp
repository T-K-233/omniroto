// The signed distance of a point to a convex hull (hull.Hull.signed_distance), shared by the Python binding
// (pieces.cpp) and the frame evaluation (engine.cpp).
#pragma once

#include <cmath>
#include <cstddef>

#include "fp.hpp"

namespace roto {

using fp::dot3_row;

// hull.closest_on_triangles for one point p and triangle (a, b, c): Voronoi regions tested in the order of the
// np.where cascade, a later region winning.
inline void closest(const double *p, const double *a, const double *b, const double *c, double *out) {
  double ab[3], ac[3], ap[3], bp[3], cp[3];
  for (int k = 0; k < 3; k++) {
    ab[k] = b[k] - a[k];
    ac[k] = c[k] - a[k];
    ap[k] = p[k] - a[k];
    bp[k] = p[k] - b[k];
    cp[k] = p[k] - c[k];
  }
  double d1 = dot3_row(ab, ap), d2 = dot3_row(ac, ap), d3 = dot3_row(ab, bp), d4 = dot3_row(ac, bp),
         d5 = dot3_row(ab, cp), d6 = dot3_row(ac, cp);
  double va = d3 * d6 - d5 * d4, vb = d5 * d2 - d1 * d6, vc = d1 * d4 - d3 * d2;
  if (d1 <= 0 && d2 <= 0) {   // vertex a
    for (int k = 0; k < 3; k++) out[k] = a[k];
  } else if (d3 >= 0 && d4 <= d3) {   // vertex b
    for (int k = 0; k < 3; k++) out[k] = b[k];
  } else if (vc <= 0 && d1 >= 0 && d3 <= 0) {   // edge ab
    double s = d1 / (d1 - d3);
    for (int k = 0; k < 3; k++) out[k] = a[k] + ab[k] * s;
  } else if (d6 >= 0 && d5 <= d6) {   // vertex c
    for (int k = 0; k < 3; k++) out[k] = c[k];
  } else if (vb <= 0 && d2 >= 0 && d6 <= 0) {   // edge ac
    double s = d2 / (d2 - d6);
    for (int k = 0; k < 3; k++) out[k] = a[k] + ac[k] * s;
  } else if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {   // edge bc
    double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    for (int k = 0; k < 3; k++) out[k] = b[k] + (c[k] - b[k]) * w;
  } else {   // face
    double den = (va + vb) + vc, s = vb / den, t = vc / den;
    for (int k = 0; k < 3; k++) out[k] = (a[k] + ab[k] * s) + ac[k] * t;
  }
}

inline double gap(const double *p, const double *q) {   // np.linalg.norm(q - p, axis=1) of one row
  const double d[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]};
  return fp::norm3_row(d);
}

// The signed distance of the point p to the hull of F faces -> distance; nout (3): the unit normal of the nearest
// surface point. A point whose largest plane value is at least far keeps that value. N (F, 3), off (F), T (F, 3, 3):
// face normals, offsets and triangles; C (F, 3), R (F): the ball of each triangle; planes (F): scratch; planes_in and
// xc_in (F), both or neither: p @ N' + off and p @ C' from numpy, whose matrix-vector product rounds in its own order.
inline double hull_distance(const double *p, size_t F, const double *N, const double *off, const double *T,
                            const double *C, const double *R, double far, double prune_tol, double *planes,
                            double *nout, const double *planes_in = nullptr, const double *xc_in = nullptr) {
  size_t k = 0;
  for (size_t f = 0; f < F; f++) {   // p @ N' + off, then the first largest
    planes[f] = planes_in ? planes_in[f] : fp::matmul3(p, N + 3 * f, 1) + off[f];
    if (planes[f] > planes[k] || (std::isnan(planes[f]) && !std::isnan(planes[k]))) k = f;
  }
  double d = planes[k];
  for (int a = 0; a < 3; a++) nout[a] = N[3 * k + a];
  if (!(d > 0.0 && d < far)) return d;
  double cp[3], best[3];   // the faces within the distance to face k (plane and ball bounds)
  closest(p, T + 9 * k, T + 9 * k + 3, T + 9 * k + 6, cp);
  double lim = gap(p, cp) + prune_tol, xx = dot3_row(p, p), dmin = INFINITY;
  for (size_t f = 0; f < F; f++) {
    double xc = xc_in ? xc_in[f] : fp::matmul3(p, C + 3 * f, 1);
    double sq = (xx - 2.0 * xc) + dot3_row(C + 3 * f, C + 3 * f);
    double reach = lim + R[f];
    if (!(planes[f] <= lim && sq <= reach * reach)) continue;
    closest(p, T + 9 * f, T + 9 * f + 3, T + 9 * f + 6, cp);
    double e = gap(p, cp);
    if (e < dmin) {   // ties: the lowest face index
      dmin = e;
      for (int a = 0; a < 3; a++) best[a] = cp[a];
    }
  }
  if (dmin < INFINITY) {   // no face passes where the rounding of sq exceeds prune_tol: the plane value stays
    d = dmin;
    if (d > 0.0)   // a point on the surface keeps the normal of its face plane
      for (int a = 0; a < 3; a++) nout[a] = (p[a] - best[a]) / d;
  }
  return d;
}

}  // namespace roto
