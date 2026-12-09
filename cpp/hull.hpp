// The signed distance of a point to a convex hull (hull.Hull.signed_distance), shared by the Python binding
// and the frame evaluation (engine.cpp).
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <memory>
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

  // The squared distance of p to a box.
  static double away(const double *p, const double *lo, const double *hi) {
    double s = 0.0;
    for (int a = 0; a < 3; a++) {
      const double e = std::max(std::max(lo[a] - p[a], p[a] - hi[a]), 0.0);
      s += e * e;
    }
    return s;
  }

  // The distance of a point p outside the hull, whose largest plane value is that of the face k -> nout. The
  // nearest triangle is the one of least computed distance, of equal ones the lowest index, in any order of
  // visit: a box is skipped only when it is farther than the best distance by more than the rounding of both. The
  // largest plane value is at most the distance, so a point over the inside of the triangle k is done. list
  // (count): the triangles to visit, ascending; null: all, through the tree.
  double outside(const double *p, size_t k, double *nout, const int *list = nullptr, int count = 0) const {
    double c[3], cp[3];
    const bool over = closest(p, tri.data() + 9 * k, tri.data() + 9 * k + 3, tri.data() + 9 * k + 6, c);
    double best = gap(p, c), lim = (best + 1e-13) * (best + 1e-13);
    int face = int(k);
    auto visit = [&](int f) {
      if (f == int(k) || away(p, box.data() + 6 * f, box.data() + 6 * f + 3) > lim) return;
      closest(p, tri.data() + 9 * f, tri.data() + 9 * f + 3, tri.data() + 9 * f + 6, cp);
      const double e = gap(p, cp);
      if (e < best || (e == best && f < face))
        best = e, lim = (e + 1e-13) * (e + 1e-13), face = f, c[0] = cp[0], c[1] = cp[1], c[2] = cp[2];
    };
    if (!over && list)
      for (int i = 0; i < count; i++) visit(list[i]);
    int stack[64], top = 0;
    if (!over && !list) stack[top++] = 0;
    while (top) {
      const Node &n = nodes[stack[--top]];
      if (away(p, n.lo, n.hi) > lim) continue;
      for (int i = n.first; i < n.first + n.count; i++) visit(order[i]);
      if (n.left < 0) continue;
      const Node &l = nodes[n.left], &r = nodes[n.left + 1];
      const bool swap = away(p, l.lo, l.hi) < away(p, r.lo, r.hi);   // the nearer child last, popped first
      stack[top++] = n.left + (swap ? 1 : 0), stack[top++] = n.left + (swap ? 0 : 1);
    }
    if (best > 0.0)   // a point on the surface keeps the normal of its face plane
      for (int a = 0; a < 3; a++) nout[a] = (p[a] - c[a]) / best;
    return best;
  }

  // The signed distance of p, negative inside; nout (3): the unit normal of the nearest surface point. Inside or on
  // the hull it is the largest plane value, with the normal of that plane (the first of equal ones); a point whose
  // largest plane value is at least far keeps that value, a lower bound of its distance. Outside, the distance to the
  // nearest triangle (of equally near ones the lowest index) and the direction from its nearest point.
  double distance(const double *p, double *nout, double far = INFINITY) const {
    size_t k;
    const double d = planes(p, k);
    for (int a = 0; a < 3; a++) nout[a] = nrm[3 * k + a];
    if (!(d > 0.0 && d < far)) return d;
    return outside(p, k, nout);
  }
};

// A grid over a hull and its surroundings. A cell lists the planes and the triangles that can decide the distance
// of a point in it, so HullTree::distance reads two short lists; the values are those of the tree to the bit. Cells
// fill on first use, from any thread, and a cell's lists depend on the hull alone.
class HullCells {
 public:
  HullCells() = default;
  // size: the edge of a cell, raised to keep the grid under most cells; pad: the reach of the grid past the hull
  explicit HullCells(const HullTree &h, double size = 0.015, double pad = 0.1, double most = 2e6) {
    double hi[3];
    for (int a = 0; a < 3; a++) lo_[a] = INFINITY, hi[a] = -INFINITY;
    for (size_t f = 0; f < h.off.size(); f++)
      for (int a = 0; a < 3; a++)
        lo_[a] = std::min(lo_[a], h.box[6 * f + a]), hi[a] = std::max(hi[a], h.box[6 * f + 3 + a]);
    for (int a = 0; a < 3; a++) lo_[a] -= pad, hi[a] += pad;
    size_ = std::max(size, std::cbrt((hi[0] - lo_[0]) * (hi[1] - lo_[1]) * (hi[2] - lo_[2]) / most));
    size_t n = 1;
    for (int a = 0; a < 3; a++) dim_[a] = long(std::ceil((hi[a] - lo_[a]) / size_)), n *= size_t(dim_[a]);
    cells_.reset(new std::atomic<Cell *>[n]);
    for (size_t i = 0; i < n; i++) cells_[i].store(nullptr, std::memory_order_relaxed);
    count_ = n;
  }
  HullCells(HullCells &&o) noexcept { *this = std::move(o); }
  HullCells &operator=(HullCells &&o) noexcept {
    clear();
    std::copy_n(o.lo_, 3, lo_), std::copy_n(o.dim_, 3, dim_);
    size_ = o.size_, count_ = o.count_, cells_ = std::move(o.cells_), o.count_ = 0;
    return *this;
  }
  ~HullCells() { clear(); }

  // HullTree::distance(p, nout) of the hull h the grid was made for.
  double distance(const HullTree &h, const double *p, double *nout) const {
    long i[3];
    for (int a = 0; a < 3; a++) {
      const double u = (p[a] - lo_[a]) / size_;
      if (!(u >= 0.0 && u < double(dim_[a]))) return h.distance(p, nout);
      i[a] = long(u);
    }
    std::atomic<Cell *> &slot = cells_[size_t((i[0] * dim_[1] + i[1]) * dim_[2] + i[2])];
    const Cell *c = slot.load(std::memory_order_acquire);
    if (!c) {
      Cell *made = build(h, i), *seen = nullptr;
      if (slot.compare_exchange_strong(seen, made, std::memory_order_acq_rel)) c = made;
      else std::free(made), c = seen;   // another thread filled it with the same lists
    }
    double d = -INFINITY;
    size_t k = 0;
    for (int j = 0; j < c->planes; j++)
      if (const double v = h.plane(p, size_t(c->idx[j])); v > d) d = v, k = size_t(c->idx[j]);
    for (int a = 0; a < 3; a++) nout[a] = h.nrm[3 * k + a];
    if (!(d > 0.0)) return d;
    return h.outside(p, k, nout, c->idx + c->planes, c->tris);
  }

 private:
  struct Cell {
    int planes, tris;
    int idx[1];   // the planes, then the triangles, each ascending
  };
  double lo_[3] = {0, 0, 0}, size_ = 1.0;
  long dim_[3] = {0, 0, 0};
  size_t count_ = 0;
  std::unique_ptr<std::atomic<Cell *>[]> cells_;

  void clear() {
    for (size_t i = 0; i < count_; i++) std::free(cells_[i].load(std::memory_order_relaxed));
    count_ = 0;
  }

  // The lists of the cell i. A plane is listed when its value somewhere in the cell reaches the largest of the
  // planes' least values there, so the largest value of any point of the cell is on the list. A triangle is listed
  // when its box is no farther from the cell than the triangle nearest the centre is from the cell's farthest
  // point. Both with a margin over the rounding of the cell of a point and of the bounds.
  Cell *build(const HullTree &h, const long *i) const {
    const size_t F = h.off.size();
    const double half = 0.5 * size_ + 1e-9;
    double ctr[3], clo[3], chi[3];
    for (int a = 0; a < 3; a++) ctr[a] = lo_[a] + (double(i[a]) + 0.5) * size_, clo[a] = ctr[a] - half, chi[a] = ctr[a] + half;
    std::vector<double> v(2 * F);
    double least = -INFINITY, most = -INFINITY;
    for (size_t f = 0; f < F; f++) {
      const double spread = half * (std::fabs(h.nx[f]) + std::fabs(h.ny[f]) + std::fabs(h.nz[f]));
      v[f] = h.plane(ctr, f), v[F + f] = spread;
      least = std::max(least, v[f] - spread), most = std::max(most, v[f] + spread);
    }
    std::vector<int> idx;
    for (size_t f = 0; f < F; f++)
      if (v[f] + v[F + f] >= least - 1e-9) idx.push_back(int(f));
    const int planes = int(idx.size());
    if (most > -1e-9) {   // a point of the cell can be outside the hull
      double best = INFINITY, c[3];
      for (size_t f = 0; f < F; f++) {
        if (HullTree::away(ctr, h.box.data() + 6 * f, h.box.data() + 6 * f + 3) > best * best) continue;
        closest(ctr, h.tri.data() + 9 * f, h.tri.data() + 9 * f + 3, h.tri.data() + 9 * f + 6, c);
        best = std::min(best, gap(ctr, c));
      }
      const double reach = best + std::sqrt(3.0) * half + 1e-9;
      for (size_t f = 0; f < F; f++) {
        const double *b = h.box.data() + 6 * f;
        double s = 0.0;
        for (int a = 0; a < 3; a++) {
          const double e = std::max(std::max(b[a] - chi[a], clo[a] - b[3 + a]), 0.0);
          s += e * e;
        }
        if (s <= reach * reach) idx.push_back(int(f));
      }
    }
    Cell *cell = static_cast<Cell *>(std::malloc(sizeof(Cell) + idx.size() * sizeof(int)));
    cell->planes = planes, cell->tris = int(idx.size()) - planes;
    std::copy(idx.begin(), idx.end(), cell->idx);
    return cell;
  }
};

}  // namespace roto
