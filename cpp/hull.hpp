// The signed distance of a point to a convex hull (hull.Hull.signed_distance), shared by the Python binding
// and the frame evaluation (engine.cpp).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <vector>

#include <immintrin.h>

#include "fp.hpp"

namespace roto {

using fp::dot3_row;

// hull.closest_on_triangles for one point p and triangle (a, b, c): Voronoi regions tested in the order of the
// np.where cascade, a later region winning -> whether the nearest point is in the open triangle.
inline bool closest(const double *p, const double *a, const double *b, const double *c, double *out) {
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
    return true;
  }
  return false;
}

inline double gap(const double *p, const double *q) {   // np.linalg.norm(q - p, axis=1) of one row
  const double d[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]};
  return fp::norm3_row(d);
}

// A convex hull: its face planes and a tree of bounding boxes over its triangles, for hull.Hull.signed_distance in
// O(F) cheap plane values and O(log F) triangles per point.
struct HullTree {
  struct Node {
    double lo[3], hi[3];
    int left, first, count;   // children left and left + 1, or the triangles order[first .. first + count)
  };
  std::vector<double> nrm, off, tri, nx, ny, nz;   // nx, ny, nz: the columns of nrm
  std::vector<double> box;                         // per triangle its bounding box, lo then hi
  std::vector<Node> nodes;
  std::vector<int> order;

  HullTree() = default;
  // nrm (F, 3), off (F), tri (F, 3, 3): the unit outward normals, offsets and triangles of the faces
  HullTree(std::vector<double> nrm_, std::vector<double> off_, std::vector<double> tri_)
      : nrm(std::move(nrm_)), off(std::move(off_)), tri(std::move(tri_)) {
    for (size_t f = 0; f < off.size(); f++) {
      nx.push_back(nrm[3 * f]), ny.push_back(nrm[3 * f + 1]), nz.push_back(nrm[3 * f + 2]);
      const double *v = tri.data() + 9 * f;
      for (int a = 0; a < 3; a++) box.push_back(std::min({v[a], v[3 + a], v[6 + a]}));
      for (int a = 0; a < 3; a++) box.push_back(std::max({v[a], v[3 + a], v[6 + a]}));
    }
    order.resize(off.size());
    std::iota(order.begin(), order.end(), 0);
    nodes.reserve(2 * order.size() + 1);
    nodes.emplace_back();
    split(0, 0, int(order.size()));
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

  // n_f . p + off_f of the face f.
  double plane(const double *p, size_t f) const {
    return std::fma(nx[f], p[0], std::fma(ny[f], p[1], std::fma(nz[f], p[2], off[f])));
  }

  // The largest plane value of p -> its first plane k. Two passes, four planes at a time with the same operations:
  // the largest value, then the first plane that has it.
  double planes(const double *p, size_t &k) const {
    const long F = long(off.size());
    const __m256d px = _mm256_set1_pd(p[0]), py = _mm256_set1_pd(p[1]), pz = _mm256_set1_pd(p[2]);
    auto four = [&](long i) {
      return _mm256_fmadd_pd(_mm256_loadu_pd(nx.data() + i), px, _mm256_fmadd_pd(_mm256_loadu_pd(ny.data() + i), py,
                 _mm256_fmadd_pd(_mm256_loadu_pd(nz.data() + i), pz, _mm256_loadu_pd(off.data() + i))));
    };
    __m256d m0 = _mm256_set1_pd(-INFINITY), m1 = m0;
    long i = 0;
    for (; i + 8 <= F; i += 8) m0 = _mm256_max_pd(m0, four(i)), m1 = _mm256_max_pd(m1, four(i + 4));
    if (i + 4 <= F) m0 = _mm256_max_pd(m0, four(i)), i += 4;
    alignas(32) double lv[4];
    _mm256_store_pd(lv, _mm256_max_pd(m0, m1));
    double d = std::max(std::max(lv[0], lv[1]), std::max(lv[2], lv[3]));
    for (; i < F; i++) d = std::max(d, plane(p, size_t(i)));
    const __m256d dv = _mm256_set1_pd(d);
    for (i = 0; i + 4 <= F; i += 4)
      if (const int hit = _mm256_movemask_pd(_mm256_cmp_pd(four(i), dv, _CMP_EQ_OQ))) {
        k = size_t(i) + size_t(__builtin_ctz(unsigned(hit)));
        return d;
      }
    for (; i < F; i++)
      if (plane(p, size_t(i)) == d) break;
    k = size_t(i);
    return d;
  }

  // The signed distance of p, negative inside; nout (3): the unit normal of the nearest surface point. Inside or on
  // the hull it is the largest plane value, with the normal of that plane (the first of equal ones); a point whose
  // largest plane value is at least far keeps that value, a lower bound of its distance. Outside, the distance to the
  // nearest triangle (of equally near ones the lowest index) and the direction from its nearest point. The largest
  // plane value is at most the distance, so a point over the inside of the triangle of that plane is done.
  double distance(const double *p, double *nout, double far = INFINITY) const {
    size_t k;
    const double d = planes(p, k);
    for (int a = 0; a < 3; a++) nout[a] = nrm[3 * k + a];
    if (!(d > 0.0 && d < far)) return d;
    auto away = [&](const double *lo, const double *hi) {   // the squared distance of p to a box
      double s = 0.0;
      for (int a = 0; a < 3; a++) {
        const double e = std::max(std::max(lo[a] - p[a], p[a] - hi[a]), 0.0);
        s += e * e;
      }
      return s;
    };
    double c[3], cp[3];   // from the triangle of the largest plane value
    const bool over = closest(p, tri.data() + 9 * k, tri.data() + 9 * k + 3, tri.data() + 9 * k + 6, c);
    double best = gap(p, c);
    int stack[64], top = 0, face = int(k);
    if (!over) stack[top++] = 0;
    while (top) {
      const Node &n = nodes[stack[--top]];
      if (away(n.lo, n.hi) > best * best) continue;
      for (int i = n.first; i < n.first + n.count; i++) {
        const int f = order[i];
        if (f == int(k) || away(box.data() + 6 * f, box.data() + 6 * f + 3) > best * best) continue;
        closest(p, tri.data() + 9 * f, tri.data() + 9 * f + 3, tri.data() + 9 * f + 6, cp);
        const double e = gap(p, cp);
        if (e < best || (e == best && f < face)) best = e, face = f, c[0] = cp[0], c[1] = cp[1], c[2] = cp[2];
      }
      if (n.left < 0) continue;
      const Node &l = nodes[n.left], &r = nodes[n.left + 1];
      const bool swap = away(l.lo, l.hi) < away(r.lo, r.hi);   // the nearer child last, popped first
      stack[top++] = n.left + (swap ? 1 : 0), stack[top++] = n.left + (swap ? 0 : 1);
    }
    if (best > 0.0)   // a point on the surface keeps the normal of its face plane
      for (int a = 0; a < 3; a++) nout[a] = (p[a] - c[a]) / best;
    return best;
  }
};

}  // namespace roto
