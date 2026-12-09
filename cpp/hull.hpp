// The signed distance of a point to a convex hull (hull.Hull.signed_distance), shared by the Python binding
// (pieces.cpp) and the frame evaluation (engine.cpp).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <vector>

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

// A convex hull with a tree of bounding boxes over its triangles: hull_distance at any distance in O(log F). The
// nearest triangle gives the distance of a point outside or inside (inside, the nearest surface point is the foot on
// the nearest face plane); the point is inside when it lies on the side of that surface point where an interior
// point g of the hull lies, as the nearest point c of a convex set to p outside it has (p - c) . (g - c) < 0.
struct HullTree {
  struct Node {
    double lo[3], hi[3];
    int left, first, count;   // children left and left + 1, or the triangles order[first .. first + count)
  };
  std::vector<double> nrm, off, tri;
  std::vector<Node> nodes;
  std::vector<int> order;
  double g[3] = {0, 0, 0};

  HullTree() = default;
  HullTree(std::vector<double> nrm_, std::vector<double> off_, std::vector<double> tri_)
      : nrm(std::move(nrm_)), off(std::move(off_)), tri(std::move(tri_)), order(off.size()) {
    std::iota(order.begin(), order.end(), 0);
    for (size_t i = 0; i < tri.size(); i++) g[i % 3] += tri[i] / double(tri.size() / 3);
    nodes.reserve(2 * off.size() + 1);
    nodes.emplace_back();
    split(0, 0, int(off.size()));
  }

  void split(int at, int first, int count) {
    Node n;
    for (int a = 0; a < 3; a++) n.lo[a] = INFINITY, n.hi[a] = -INFINITY;
    auto centre = [&](int f, int a) { return tri[9 * f + a] + tri[9 * f + 3 + a] + tri[9 * f + 6 + a]; };
    for (int i = first; i < first + count; i++)
      for (int k = 0; k < 9; k++) {
        const double x = tri[9 * order[i] + k];
        n.lo[k % 3] = std::min(n.lo[k % 3], x), n.hi[k % 3] = std::max(n.hi[k % 3], x);
      }
    n.left = -1, n.first = first, n.count = count;
    if (count > 4) {
      int a = 0;
      for (int k = 1; k < 3; k++)
        if (n.hi[k] - n.lo[k] > n.hi[a] - n.lo[a]) a = k;
      std::nth_element(order.begin() + first, order.begin() + first + count / 2, order.begin() + first + count,
                       [&](int x, int y) { return centre(x, a) < centre(y, a); });
      n.left = int(nodes.size()), n.count = 0;
      nodes.emplace_back(), nodes.emplace_back();
      nodes[at] = n;
      split(n.left, first, count / 2), split(n.left + 1, first + count / 2, count - count / 2);
      return;
    }
    nodes[at] = n;
  }

  // The signed distance of p; nout (3): the unit normal of the nearest surface point.
  double distance(const double *p, double *nout) const {
    auto bound = [&](const Node &n) {   // the squared distance of p to the box of n
      double s = 0.0;
      for (int a = 0; a < 3; a++) {
        const double e = std::max(std::max(n.lo[a] - p[a], p[a] - n.hi[a]), 0.0);
        s += e * e;
      }
      return s;
    };
    int stack[64], top = 0, face = -1;
    double best = INFINITY, c[3] = {0, 0, 0}, cp[3];
    stack[top++] = 0;
    while (top) {
      const Node &n = nodes[stack[--top]];
      if (bound(n) > best * best) continue;
      for (int i = n.first; i < n.first + n.count; i++) {
        const int f = order[i];
        closest(p, tri.data() + 9 * f, tri.data() + 9 * f + 3, tri.data() + 9 * f + 6, cp);
        const double e = gap(p, cp);
        if (e < best || (e == best && f < face)) best = e, face = f, c[0] = cp[0], c[1] = cp[1], c[2] = cp[2];
      }
      if (n.left < 0) continue;
      const bool swap = bound(nodes[n.left]) < bound(nodes[n.left + 1]);   // the nearer child last, popped first
      stack[top++] = n.left + (swap ? 1 : 0), stack[top++] = n.left + (swap ? 0 : 1);
    }
    const double side = (p[0] - c[0]) * (g[0] - c[0]) + (p[1] - c[1]) * (g[1] - c[1]) + (p[2] - c[2]) * (g[2] - c[2]);
    if (best > 0.0 && side < 0.0) {
      for (int a = 0; a < 3; a++) nout[a] = (p[a] - c[a]) / best;
      return best;
    }
    for (int a = 0; a < 3; a++) nout[a] = nrm[3 * face + a];
    return fp::matmul3(p, nrm.data() + 3 * face, 1) + off[face];   // inside: the value of the nearest face plane
  }
};

}  // namespace roto
