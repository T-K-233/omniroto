// Pair distances and gradients of collision.CollisionPairs: a broad phase of bounding spheres and oriented boxes,
// then mj_geomDistance on the geom pairs it keeps. Float operations follow numpy's order (fp.hpp).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

#include <mujoco/mujoco.h>

#include <nanobind/stl/optional.h>

#include "bind.hpp"
#include "fp.hpp"

namespace roto {

// Lower bound of the distance of two geoms from their oriented bounding boxes: the largest gap between the boxes along
// the face normals of either box (a projection on a unit axis shortens every distance), less 1e-9. Positions xa, xb,
// row-major orientations Ra, Rb; box centres ca, cb and half sizes ha, hb in the geom frames.
inline double box_gap(const double *xa, const double *Ra, const double *xb, const double *Rb, const double *ca,
               const double *cb, const double *ha, const double *hb) {
  using fp::rowdot, fp::coldot, fp::maximum;
  double t[3], M[9];
  for (int i = 0; i < 3; i++) t[i] = (xb[i] + rowdot(Rb + 3 * i, cb)) - (xa[i] + rowdot(Ra + 3 * i, ca));
  for (int i = 0; i < 3; i++)   // |Ra' Rb|
    for (int j = 0; j < 3; j++) M[3 * i + j] = std::fabs(coldot(Ra + i, Rb + j, 3));
  double gap_a = 0.0, gap_b = 0.0;
  for (int i = 0; i < 3; i++) {
    double ga = (std::fabs(coldot(Ra + i, t)) - ha[i]) - rowdot(M + 3 * i, hb);   // |Ra' t| - ha - M hb
    double gb = (std::fabs(coldot(Rb + i, t)) - hb[i]) - coldot(M + i, ha);       // |Rb' t| - hb - M' ha
    gap_a = i == 0 ? ga : maximum(gap_a, ga);
    gap_b = i == 0 ? gb : maximum(gap_b, gb);
  }
  return maximum(gap_a, gap_b) - 1e-9;
}

class Pairs {
  template <class A>
  static auto vec(const A &a) { return std::vector(a.data(), a.data() + a.size()); }

 public:
  // Flat geom pairs, pair-major: geoms a and b, their body pair, the call order (swap: b first), the first geom pair
  // and count of each body pair, and per geom the bounding radius and box.
  Pairs(Ints gp_a, Ints gp_b, Ints gp_pair, Bools gp_swap, Ints gp_start, Ints gp_count, In<-1> rbound,
        In<-1, 3> aabb_c, In<-1, 3> aabb_h)
      : a_(vec(gp_a)), b_(vec(gp_b)), pair_(vec(gp_pair)), swap_(vec(gp_swap)), start_(vec(gp_start)),
        count_(vec(gp_count)), rb_(vec(rbound)), cen_(vec(aabb_c)), half_(vec(aabb_h)) {
    size_t G = a_.size(), ngeom = rb_.size();
    if (b_.size() != G || pair_.size() != G || swap_.size() != G || start_.size() != count_.size() ||
        aabb_c.shape(0) != ngeom || aabb_h.shape(0) != ngeom)
      throw nb::value_error("Pairs: inconsistent geom-pair arrays");
    check_range(a_.data(), G, ngeom, "Pairs: geom out of range");
    check_range(b_.data(), G, ngeom, "Pairs: geom out of range");
    check_range(pair_.data(), G, start_.size(), "Pairs: pair index out of range");
    for (size_t p = 0; p < start_.size(); p++)
      if (start_[p] < 0 || count_[p] < 0 || size_t(start_[p]) + size_t(count_[p]) > G)
        throw nb::value_error("Pairs: geom pairs of a body pair out of range");
  }

  // CollisionPairs.query: pair distances of the pose of data at the cutoff, for `pairs` only when given -> (dist (P,),
  // p1 (P, 3), p2 (P, 3), lower (P,)). `known` = (cutoff, dist, p1, p2, lower) is an earlier query of the same pose.
  // A known cutoff >= cutoff answers alone and returns known's lower; else only the capped pairs whose lower bound
  // is under the cutoff are queried.
  nb::tuple query(uintptr_t model, uintptr_t data, double cutoff, std::optional<nb::tuple> known,
                  std::optional<Ints> pairs) {
    const mjModel *m = reinterpret_cast<const mjModel *>(model);
    mjData *d = reinterpret_cast<mjData *>(data);
    if (size_t(m->ngeom) != rb_.size()) throw nb::value_error("Pairs: the model has another geom count");
    size_t P = start_.size();
    if (!known) {
      std::vector<int64_t> j(pairs ? 0 : a_.size());
      std::iota(j.begin(), j.end(), 0);
      if (pairs) j = geom_pairs_of(std::vector<int64_t>(pairs->data(), pairs->data() + pairs->size()));
      return run(m, d, cutoff, j);
    }
    if (known->size() != 5) throw nb::value_error("Pairs.query: known holds (cutoff, dist, p1, p2, lower)");
    double kc = nb::cast<double>((*known)[0]);
    auto kd = nb::cast<In<-1>>((*known)[1]), kl = nb::cast<In<-1>>((*known)[4]);
    auto k1 = nb::cast<In<-1, 3>>((*known)[2]), k2 = nb::cast<In<-1, 3>>((*known)[3]);
    if (kd.shape(0) != P || kl.shape(0) != P || k1.shape(0) != P || k2.shape(0) != P)
      throw nb::value_error("Pairs.query: known has another pair count");
    Out dist = new_array({P}), p1 = new_array({P, 3}), p2 = new_array({P, 3});
    if (kc >= cutoff) {
      for (size_t i = 0; i < P; i++) {
        bool under = kd.data()[i] < cutoff;
        dist.data()[i] = under ? kd.data()[i] : cutoff;
        for (int c = 0; c < 3; c++) {
          p1.data()[3 * i + c] = under ? k1.data()[3 * i + c] : 0.0;
          p2.data()[3 * i + c] = under ? k2.data()[3 * i + c] : 0.0;
        }
      }
      return nb::make_tuple(dist, p1, p2, (*known)[4]);
    }
    Out lb = new_array({P});
    std::vector<bool> want(P, !pairs);
    if (pairs) {
      check_range(pairs->data(), pairs->size(), P, "Pairs: pair index out of range");
      for (size_t k = 0; k < pairs->size(); k++) want[size_t(pairs->data()[k])] = true;
    }
    std::vector<int64_t> ask;
    for (size_t i = 0; i < P; i++) {
      bool capped = kd.data()[i] >= kc;
      dist.data()[i] = capped ? cutoff : kd.data()[i];
      std::copy_n(k1.data() + 3 * i, 3, p1.data() + 3 * i);
      std::copy_n(k2.data() + 3 * i, 3, p2.data() + 3 * i);
      lb.data()[i] = kl.data()[i];
      if (capped && kl.data()[i] < cutoff && want[i]) ask.push_back(int64_t(i));
    }
    if (!ask.empty()) {
      std::vector<int64_t> j = geom_pairs_of(ask);
      nb::tuple r = run(m, d, cutoff, j);
      auto rd = nb::cast<Out>(r[0]), r1 = nb::cast<Out>(r[1]), r2 = nb::cast<Out>(r[2]), rl = nb::cast<Out>(r[3]);
      for (int64_t i : ask) {
        dist.data()[i] = rd.data()[i];
        std::copy_n(r1.data() + 3 * i, 3, p1.data() + 3 * i);
        std::copy_n(r2.data() + 3 * i, 3, p2.data() + 3 * i);
        lb.data()[i] = rl.data()[i];
      }
    }
    return nb::make_tuple(dist, p1, p2, lb);
  }

 private:
  // The broad-phase bound of geom pair jj, geoms at gx (ngeom, 3) and gm (ngeom, 9): the gap of the bounding
  // spheres, raised to the box gap when it is under the cutoff.
  double geom_bound(int64_t jj, const double *gx, const double *gm, double cutoff) const {
    int64_t ga = a_[jj], gb = b_[jj];
    const double *xa = gx + ga * 3, *xb = gx + gb * 3;
    double sep[3] = {xa[0] - xb[0], xa[1] - xb[1], xa[2] - xb[2]};
    double lower = (fp::norm3_row(sep) - rb_[ga]) - rb_[gb];
    if (!(lower < cutoff)) return lower;
    return fp::maximum(lower, box_gap(xa, gm + ga * 9, xb, gm + gb * 9, &cen_[3 * ga], &cen_[3 * gb], &half_[3 * ga],
                                      &half_[3 * gb]));
  }

  // The query of geom pair jj (bound lo) for a pair whose least distance so far is cur: skipped when lo is at least
  // cur, else mj_geomDistance at the cutoff cur (the cutoff while cur is not positive), lower geom type first. A lower
  // distance becomes cur, with its witness points in pair order in p1, p2.
  void geom_query(const mjModel *m, mjData *d, int64_t jj, double lo, double cutoff, double &cur, double *p1,
                  double *p2) {
    if (lo >= cur) return;
    int g1 = int(swap_[jj] ? b_[jj] : a_[jj]), g2 = int(swap_[jj] ? a_[jj] : b_[jj]);
    double dd = mj_geomDistance(m, d, g1, g2, cur > 0.0 ? cur : cutoff, ft_);
    if (dd < cur) {
      cur = dd;
      std::copy_n(swap_[jj] ? ft_ + 3 : ft_, 3, p1);
      std::copy_n(swap_[jj] ? ft_ : ft_ + 3, 3, p2);
    }
  }

  // The geom pairs of the body pairs u, in pair order, each pair once.
  std::vector<int64_t> geom_pairs_of(std::vector<int64_t> u) const {
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    check_range(u.data(), u.size(), start_.size(), "Pairs: pair index out of range");
    std::vector<int64_t> j;
    for (int64_t p : u)
      for (int64_t k = 0; k < count_[p]; k++) j.push_back(start_[p] + k);
    return j;
  }

  // The queries of the geom pairs j in the pose of data -> (dist (P,), p1 (P, 3), p2 (P, 3), lower (P,)).
  nb::tuple run(const mjModel *m, mjData *d, double cutoff, const std::vector<int64_t> &j) {
    size_t P = start_.size(), n = j.size();
    Out dist = new_array({P}), p1 = new_array({P, 3}), p2 = new_array({P, 3}), lb = new_array({P});
    std::fill_n(dist.data(), P, cutoff);
    std::fill_n(p1.data(), P * 3, 0.0);
    std::fill_n(p2.data(), P * 3, 0.0);
    // broad phase: the sphere gap of every candidate, then the box gap of those under the cutoff
    std::vector<double> bound(n);
    std::vector<size_t> near;
    for (size_t k = 0; k < n; k++) {
      bound[k] = geom_bound(j[k], d->geom_xpos, d->geom_xmat, cutoff);
      if (bound[k] < cutoff) near.push_back(k);
    }
    // per pair, the lowest bound first (np.lexsort: stable)
    std::stable_sort(near.begin(), near.end(), [&](size_t x, size_t y) {
      if (pair_[j[x]] != pair_[j[y]]) return pair_[j[x]] < pair_[j[y]];
      return bound[x] < bound[y];
    });
    for (size_t k : near) {
      size_t at = size_t(pair_[j[k]]);
      geom_query(m, d, j[k], bound[k], cutoff, dist.data()[at], p1.data() + 3 * at, p2.data() + 3 * at);
    }
    // lower bounds: per pair the least geom-pair bound, at least the cutoff; the distance under the cutoff
    std::fill_n(lb.data(), P, INFINITY);
    for (size_t k = 0; k < n; k++) {
      size_t at = size_t(pair_[j[k]]);
      lb.data()[at] = fp::minimum(lb.data()[at], fp::maximum(bound[k], cutoff));
    }
    for (size_t at = 0; at < P; at++) {
      if (std::isinf(lb.data()[at])) lb.data()[at] = cutoff;
      if (dist.data()[at] < cutoff) lb.data()[at] = dist.data()[at];
    }
    return nb::make_tuple(dist, p1, p2, lb);
  }

  std::vector<int64_t> a_, b_, pair_;
  std::vector<bool> swap_;
  std::vector<int64_t> start_, count_;
  std::vector<double> rb_, cen_, half_;
  mjtNum ft_[6] = {0, 0, 0, 0, 0, 0};   // from-to points of the last mj_geomDistance
};

// The Jacobian of one witness point p fixed in body b: J (3, nv) = jacp - cross(r, jacr), r = p - xpos_b, each row
// as jacp_k - (r_i jacr_j - r_j jacr_i); jacp, jacr (nbody, 3, nv) and xpos (nbody, 3) of the pose.
inline void witness_jacobian(const double *jacp, const double *jacr, const double *xpos, size_t nv, int64_t b,
                             const double *p, double *J) {
  const double *x = xpos + 3 * b, *Jp = jacp + b * 3 * nv, *Jr = jacr + b * 3 * nv;
  const double r[3] = {p[0] - x[0], p[1] - x[1], p[2] - x[2]};
  for (size_t c = 0; c < nv; c++) {
    J[c] = Jp[c] - (r[1] * Jr[2 * nv + c] - r[2] * Jr[nv + c]);
    J[nv + c] = Jp[nv + c] - (r[2] * Jr[c] - r[0] * Jr[2 * nv + c]);
    J[2 * nv + c] = Jp[2 * nv + c] - (r[0] * Jr[nv + c] - r[1] * Jr[c]);
  }
}

}  // namespace roto

namespace {

using roto::Bools, roto::In, roto::Ints, roto::Out, roto::Pairs, roto::Stack;

// CollisionPairs.gradients of the selected pairs; jacp, jacr (nbody, 3, nv) -> (K, nv). The row of a pair of bodies
// b1, b2 under the cutoff (distance d) is u = (p2 - p1) / |p2 - p1| (negated when d < 0) times the witness Jacobian of
// p2 in b2 minus that of p1 in b1. Pairs at the cap or with witness points closer than 1e-12 get zero rows.
Out pair_gradients(Stack jacp, Stack jacr, In<-1, 3> xpos, roto::Arr<int64_t, -1, 2> body_pairs, In<-1, 3> p1,
                   In<-1, 3> p2, In<-1> dist, double cutoff) {
  size_t K = dist.shape(0), nb = jacp.shape(0), nv = jacp.shape(2);
  if (body_pairs.shape(0) != K || p1.shape(0) != K || p2.shape(0) != K || jacr.shape(0) != nb || jacp.shape(1) != 3 ||
      jacr.shape(1) != 3 || jacr.shape(2) != nv || xpos.shape(0) != nb)
    throw nb::value_error("pair_gradients: shapes differ");
  roto::check_range(body_pairs.data(), 2 * K, nb, "pair_gradients: body id out of range");
  Out grad = roto::new_array({K, nv});
  std::fill_n(grad.data(), K * nv, 0.0);
  std::vector<double> J1(3 * nv), J2(3 * nv);
  for (size_t k = 0; k < K; k++) {
    const double d = dist.data()[k], *a = p1.data() + 3 * k, *b = p2.data() + 3 * k;
    if (!(d < cutoff)) continue;
    roto::witness_jacobian(jacp.data(), jacr.data(), xpos.data(), nv, body_pairs.data()[2 * k], a, J1.data());
    roto::witness_jacobian(jacp.data(), jacr.data(), xpos.data(), nv, body_pairs.data()[2 * k + 1], b, J2.data());
    const double sep[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    double norm = roto::fp::norm3(sep);
    if (norm < 1e-12) continue;   // coincident witness points: no direction
    double u[3] = {sep[0] / norm, sep[1] / norm, sep[2] / norm};
    if (d < 0)
      for (double &v : u) v = -v;
    for (size_t c = 0; c < 3 * nv; c++) J2[c] = J2[c] - J1[c];   // dJ
    for (size_t j = 0; j < nv; j++) grad.data()[k * nv + j] = roto::fp::gemv3(u, J2.data() + j, long(nv), long(j));
  }
  return grad;
}

}  // namespace

void bind_pairs(nb::module_ &m) {
  using nb::arg;
  nb::class_<Pairs>(m, "Pairs", "The pair distances of collision.CollisionPairs.")
      .def(nb::init<Ints, Ints, Ints, Bools, Ints, Ints, In<-1>, In<-1, 3>, In<-1, 3>>(),
           arg("gp_a"), arg("gp_b"), arg("gp_pair"), arg("gp_swap"), arg("gp_start"), arg("gp_count"), arg("rbound"),
           arg("aabb_c"), arg("aabb_h"))
      .def("query", &Pairs::query, arg("model"), arg("data"), arg("cutoff"), arg("known").none(),
           arg("pairs").none(), "CollisionPairs.query of the pose of data -> (dist, p1, p2, lower).");
  m.def("pair_gradients", &pair_gradients, arg("jacp"), arg("jacr"), arg("xpos"), arg("body_pairs"), arg("p1"), arg("p2"),
        arg("dist"), arg("cutoff"), "CollisionPairs.gradients of the selected pairs -> (K, nv).");
}
