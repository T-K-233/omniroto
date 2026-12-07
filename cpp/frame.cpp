// Kernels of the frame linearisation: body Jacobians, body-fixed point offsets and Jacobians (kin); the distances of
// points and floor samples to the ground, the ground rows and the least-norm QP of the root shift that clears them,
// the shorter of two local least-norm descents (ground.distance, ground.normal, Solver.FloorSamples,
// Solver.restore_ground); Huber costs (retarget.contacts).
// Arithmetic follows numpy's order (fp.hpp).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include <mujoco/mujoco.h>

#include <nanobind/stl/optional.h>

#include "bind.hpp"
#include "fp.hpp"

namespace {

using roto::In, roto::Ints, roto::Out, roto::Stack;
using roto::check_range, roto::fp::maximum, roto::fp::minimum;
using Pairs = roto::Arr<int64_t, -1, 2>;
using Boxes = In<-1, 6>;

// kin.body_jacobians: mj_jacBody of every body but the world -> (jacp, jacr), (nbody, 3, nv) each; the world rows
// are zero.
nb::tuple body_jacobians(uintptr_t model, uintptr_t data) {
  const mjModel *m = reinterpret_cast<const mjModel *>(model);
  const mjData *d = reinterpret_cast<const mjData *>(data);
  size_t nb = size_t(m->nbody), nv = size_t(m->nv);
  Out jacp = roto::new_array({nb, 3, nv}), jacr = roto::new_array({nb, 3, nv});
  std::fill_n(jacp.data(), 3 * nv, 0.0);
  std::fill_n(jacr.data(), 3 * nv, 0.0);
  for (size_t b = 1; b < nb; b++) mj_jacBody(m, d, jacp.data() + b * 3 * nv, jacr.data() + b * 3 * nv, int(b));
  return nb::make_tuple(jacp, jacr);
}

// retarget.contacts.huber of n residuals r with slopes w -> (value, gradient, curvature).
nb::tuple huber(In<-1> r, In<-1> w, double delta) {
  size_t n = r.shape(0);
  if (w.shape(0) != n) throw nb::value_error("huber: r and w differ in length");
  Out val = roto::new_array({n}), grad = roto::new_array({n}), curv = roto::new_array({n});
  for (size_t i = 0; i < n; i++) {
    double x = r.data()[i], s = w.data()[i], a = std::fabs(x);
    if (a <= delta) {
      val.data()[i] = s * x * x / (2.0 * delta);
      grad.data()[i] = s * x / delta;
      curv.data()[i] = s / delta;
    } else {
      double sign = x > 0.0 ? 1.0 : x < 0.0 ? -1.0 : x == 0.0 ? 0.0 : x;   // np.sign, NaN kept
      val.data()[i] = s * (a - 0.5 * delta);
      grad.data()[i] = s * sign;
      curv.data()[i] = s / maximum(a, delta);
    }
  }
  return nb::make_tuple(val, grad, curv);
}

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

// kin.point_jacobians (normal false): jacp_b - [r]x @ jacr_b; kin.normal_jacobians (normal true): -[r]x @ jacr_b
// -> (N, 3, nv). [r]x holds +0 on its diagonal; the normal form negates every entry, zeros included, before the
// product.
Out point_jacobians(Stack jacp, Stack jacr, Ints bids, In<-1, 3> r, bool normal) {
  size_t n = r.shape(0), nv = jacr.shape(2), nb = jacr.shape(0);
  if (bids.shape(0) != n || jacr.shape(1) != 3 ||
      (!normal && (jacp.shape(0) != nb || jacp.shape(1) != 3 || jacp.shape(2) != nv)))
    throw nb::value_error("point_jacobians: shapes differ");
  check_range(bids.data(), n, nb, "point_jacobians: body id out of range");
  Out out = roto::new_array({n, 3, nv});
  for (size_t i = 0; i < n; i++) {
    const double x = r.data()[3 * i], y = r.data()[3 * i + 1], z = r.data()[3 * i + 2];
    double S[9] = {0.0, -z, y, z, 0.0, -x, -y, x, 0.0};
    if (normal)
      for (double &s : S) s = -s;
    size_t b = size_t(bids.data()[i]);
    const double *Jr = jacr.data() + b * 3 * nv;
    double *o = out.data() + i * 3 * nv;
    for (int a = 0; a < 3; a++)
      for (size_t c = 0; c < nv; c++) {
        double v = roto::fp::matmul3(S + 3 * a, Jr + c, long(nv));
        o[a * nv + c] = normal ? v : jacp.data()[b * 3 * nv + a * nv + c] - v;
      }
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

// Solver.FloorSamples.heights of the floor samples in one pose: body origins xpos (nbody, 3) and orientations xmat
// (nbody, 3, 3); the bodies that carry samples, `bodies` (B,), with their sample radius `radius` (B,); per sample its
// entry body_pos in `bodies`, its body id bids and its point `local` in the body frame -> (h (N,), and per pair:
// sample, box, distance d, gradient g (3,)). A body is measured when the distance of its origin less its sample
// radius, a lower bound of the ground distance of its samples (distances change by at most the motion of the point),
// is under reach, or when it holds a sample of want (n, 2). h is the distance of every sample to the ground, the least
// over the boxes, for the samples of a measured body, and the body bound for the others. The pairs (sample, box), in
// (sample, box) order, are those of a measured body under reach and those of want.
nb::tuple ground_query(In<-1, 3> xpos, Stack xmat, Ints bodies, In<-1> radius, Ints body_pos, Ints bids,
                       In<-1, 3> local, Boxes boxes, double reach, std::optional<Pairs> want) {
  const char *what = "ground_query: the sample arrays differ";
  size_t B = bodies.shape(0), nb = xpos.shape(0), N = bids.shape(0), P = boxes.shape(0);
  if (radius.shape(0) != B || body_pos.shape(0) != N || local.shape(0) != N || xmat.shape(0) != nb ||
      xmat.shape(1) != 3 || xmat.shape(2) != 3)
    throw nb::value_error(what);
  check_range(bodies.data(), B, nb, what);
  check_range(bids.data(), N, nb, what);
  check_range(body_pos.data(), N, B, what);
  std::vector<char> wanted(want ? N * P : 0, 0), near(B, 0);
  for (size_t i = 0; want && i < want->shape(0); i++) {
    int64_t s = want->data()[2 * i], p = want->data()[2 * i + 1];
    if (s < 0 || size_t(s) >= N || p < 0 || size_t(p) >= P) throw nb::index_error("ground_query: want out of range");
    wanted[size_t(s) * P + size_t(p)] = near[size_t(body_pos.data()[s])] = 1;
  }
  std::vector<double> low(B);
  for (size_t i = 0; i < B; i++) {
    double dmin = INFINITY, d, g[3];
    for (size_t p = 0; p < P; p++) {
      box_distance(xpos.data() + 3 * bodies.data()[i], boxes.data() + 6 * p, d, g);
      if (d < dmin) dmin = d;
    }
    low[i] = dmin - radius.data()[i];
    near[i] = near[i] || low[i] < reach;
  }
  Out h = roto::new_array({N});
  std::vector<int64_t> ps, pp;
  std::vector<double> pd, pg;
  for (size_t s = 0; s < N; s++) {
    size_t k = size_t(body_pos.data()[s]);
    if (!near[k]) {
      h.data()[s] = low[k];
      continue;
    }
    double x[3], hmin = INFINITY, d, g[3];
    const double *R = xmat.data() + 9 * bids.data()[s], *o = xpos.data() + 3 * bids.data()[s];
    for (int a = 0; a < 3; a++) x[a] = o[a] + roto::fp::rowdot(R + 3 * a, local.data() + 3 * s);   // xpos_b + R_b p
    for (size_t p = 0; p < P; p++) {
      box_distance(x, boxes.data() + 6 * p, d, g);
      if (d < hmin) hmin = d;
      if (d < reach || (want && wanted[s * P + p])) {
        ps.push_back(int64_t(s));
        pp.push_back(int64_t(p));
        pd.push_back(d);
        pg.insert(pg.end(), g, g + 3);
      }
    }
    h.data()[s] = hmin;
  }
  size_t n = ps.size();
  return nb::make_tuple(h, roto::to_array(ps, {n}), roto::to_array(pp, {n}), roto::to_array(pd, {n}),
                        roto::to_array(pg, {n, 3}));
}

// Solver.restore_ground: the least-norm translation d (3,) with G_i . d >= b_i for every row i of (G (n, 3), b (n,)),
// by the dual active-set method of D. Goldfarb and A. Idnani (Math. Programming 27, 1983) for the Hessian I. From
// d = 0 the most violated row (by more than 1e-12) joins the active set, after the active rows whose multipliers the
// move would turn negative leave it, until every row holds. -> (d, conflict): conflict is empty when every row holds;
// otherwise the rows that no d holds together (the joining row and the active rows that oppose it), d the last iterate.
nb::tuple least_norm(In<-1, 3> G, In<-1> b) {
  const size_t n = G.shape(0);
  if (b.shape(0) != n) throw nb::value_error("least_norm: G and b differ in length");
  const double *g = G.data();
  Out d = roto::new_array({3});
  double *x = d.data();
  x[0] = x[1] = x[2] = 0.0;
  auto dot = [](const double *u, const double *v) { return (u[0] * v[0] + u[1] * v[1]) + u[2] * v[2]; };
  auto slack = [&](size_t i) { return dot(g + 3 * i, x) - b.data()[i]; };
  std::vector<size_t> act;   // active rows, at most 3 with independent normals
  std::vector<double> lam;   // their multipliers
  std::vector<int64_t> conflict;
  for (size_t it = 0;; it++) {
    if (it > 10 * n + 10) throw nb::value_error("least_norm: the active set cycles");
    size_t p = n;
    double worst = -1e-12;
    for (size_t i = 0; i < n; i++)
      if (slack(i) < worst) worst = slack(i), p = i;
    if (p == n) break;
    const double *gp = g + 3 * p;
    double lp = 0.0;
    for (;;) {
      // r = (N'N)^-1 N' g_p over the active normals N (independent unit vectors: N'N is positive definite), by
      // Gaussian elimination; z = g_p - N r
      size_t k = act.size();
      double M[3][4], r[3], z[3] = {gp[0], gp[1], gp[2]};
      for (size_t i = 0; i < k; i++) {
        for (size_t j = 0; j < k; j++) M[i][j] = dot(g + 3 * act[i], g + 3 * act[j]);
        M[i][k] = dot(g + 3 * act[i], gp);
      }
      for (size_t c = 0; c < k; c++)
        for (size_t i = c + 1; i < k; i++) {
          double f = M[i][c] / M[c][c];
          for (size_t j = c; j <= k; j++) M[i][j] -= f * M[c][j];
        }
      for (size_t i = k; i-- > 0;) {
        r[i] = M[i][k];
        for (size_t j = i + 1; j < k; j++) r[i] -= M[i][j] * r[j];
        r[i] /= M[i][i];
        for (int a = 0; a < 3; a++) z[a] -= r[i] * g[3 * act[i] + a];
      }
      double t1 = k < 3 && dot(z, z) > 1e-14 ? -slack(p) / dot(z, gp) : INFINITY, t2 = INFINITY;   // 3 rows span R^3
      size_t drop = k;
      for (size_t j = 0; j < k; j++)
        if (r[j] > 0.0 && lam[j] / r[j] < t2) t2 = lam[j] / r[j], drop = j;
      double t = std::min(t1, t2);
      if (std::isinf(t)) {
        conflict.push_back(int64_t(p));
        for (size_t j = 0; j < k; j++)
          if (r[j] < 0.0) conflict.push_back(int64_t(act[j]));
        return nb::make_tuple(d, roto::to_array(conflict, {conflict.size()}));
      }
      if (std::isfinite(t1))
        for (int a = 0; a < 3; a++) x[a] += t * z[a];
      for (size_t j = 0; j < k; j++) lam[j] -= t * r[j];
      lp += t;
      if (t1 <= t2) {
        act.push_back(p);
        lam.push_back(lp);
        break;
      }
      act.erase(act.begin() + long(drop));
      lam.erase(lam.begin() + long(drop));
    }
  }
  return nb::make_tuple(d, roto::to_array(conflict, {0}));
}

// Solver.FloorSamples.undominated of two or more rows: the rows (sample idx, box, gradient g) that no other row of
// the same body, box and face dominates over the step box [lx, ux] -> their positions, ascending. A row whose
// gradient is not a face normal s e_k is a group of its own. In a group the row of a sample at world offset r reads
// d_b + s r_k + s r_k2 U - s r_k1 W + (terms shared by the group) >= margin, with U = (jacr_b dq)_k1 and
// W = (jacr_b dq)_k2, (k, k1, k2) cyclic; over the box (U, W) lies in a rectangle. Rows are stably sorted by group,
// and each gets corner heights and 10 keys (corners, edge midpoints, mean, max). The first lowest row per key and
// group is that key's champion, and only the champions are tested as dominators.
nb::ndarray<nb::numpy, int64_t> ground_undominated(Stack jacr, Stack xmat, Ints bids, In<-1, 3> local, Ints idx,
                                                   Ints box, In<-1, 3> g, In<-1> lx, In<-1> ux) {
  size_t n = idx.shape(0), nb = jacr.shape(0), nv = jacr.shape(2);
  if (n < 2 || box.shape(0) != n || g.shape(0) != n || jacr.shape(1) != 3 || xmat.shape(0) != nb ||
      xmat.shape(1) != 3 || xmat.shape(2) != 3 || local.shape(0) != bids.shape(0) || lx.shape(0) != nv ||
      ux.shape(0) != nv)
    throw nb::value_error("ground_undominated: shapes differ");
  check_range(idx.data(), n, bids.shape(0), "ground_undominated: sample id out of range");
  std::vector<int64_t> face(n);   // 2 k + 1 for the normal -e_k, 2 k for +e_k, 6 + position for any other gradient
  for (size_t i = 0; i < n; i++) {
    const double *gi = g.data() + 3 * i;
    int nz = 0, k = 0;
    for (int a = 0; a < 3; a++)
      if (gi[a] != 0.0) nz++, k = a;
    face[i] = nz == 1 && std::fabs(gi[k]) == 1.0 ? 2 * k + (gi[k] < 0.0) : 6 + int64_t(i);
  }
  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; i++) order[i] = i;
  auto key = [&](size_t i) { return std::make_tuple(bids.data()[idx.data()[i]], box.data()[i], face[i]); };
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t c) { return key(a) < key(c); });
  std::vector<int64_t> id(n), b(n);
  for (size_t i = 0; i < n; i++) {
    id[i] = idx.data()[order[i]];
    b[i] = bids.data()[id[i]];
    if (b[i] < 0 || size_t(b[i]) >= nb) throw nb::index_error("ground_undominated: body id out of range");
  }
  std::vector<double> h(4 * n), keys(10 * n), lo(nv), hi(nv);
  std::vector<size_t> seg(n), start;
  for (size_t i = 0; i < n; i++) {
    if (i == 0 || key(order[i]) != key(order[i - 1])) start.push_back(i);
    seg[i] = start.size() - 1;
  }
  double U[2] = {0, 0}, W[2] = {0, 0};
  for (size_t i = 0; i < n; i++) {
    int64_t f = face[order[i]];
    if (f >= 6) continue;   // a group of its own: kept
    int k = int(f / 2), k1 = (k + 1) % 3, k2 = (k + 2) % 3;
    double s = f % 2 ? -1.0 : 1.0;
    if (start[seg[i]] == i) {   // the rate ranges of the group: [sum min(j lx, j ux), sum max(j lx, j ux)]
      for (int c = 0; c < 2; c++) {
        const double *j = jacr.data() + (size_t(b[i]) * 3 + size_t(c == 0 ? k1 : k2)) * nv;
        for (size_t m = 0; m < nv; m++) {
          double p = j[m] * lx.data()[m], q = j[m] * ux.data()[m];
          lo[m] = minimum(p, q);
          hi[m] = maximum(p, q);
        }
        double *out = c == 0 ? U : W;
        out[0] = roto::fp::row_sum(lo.data(), long(nv));
        out[1] = roto::fp::row_sum(hi.data(), long(nv));
      }
    }
    const double *R = xmat.data() + 9 * b[i], *p = local.data() + 3 * id[i];
    double r[3];
    for (int a = 0; a < 3; a++) r[a] = roto::fp::rowdot(R + 3 * a, p);
    double ra = s * r[k], rb = s * r[k2], rc = s * r[k1];
    double *hs = h.data() + 4 * i, *ks = keys.data() + 10 * i;
    for (int u = 0; u < 2; u++)
      for (int w = 0; w < 2; w++) hs[2 * u + w] = (ra + rb * U[u]) - rc * W[w];
    const int ea[4] = {0, 1, 3, 2}, eb[4] = {1, 3, 2, 0};
    for (int m = 0; m < 4; m++) {
      ks[m] = hs[m];
      ks[4 + m] = 0.5 * (hs[ea[m]] + hs[eb[m]]);
    }
    ks[8] = roto::fp::row_sum(hs, 4) / 4.0;
    ks[9] = maximum(maximum(maximum(hs[0], hs[1]), hs[2]), hs[3]);
  }
  // per group and key: the least key, then the first row at it (the champion)
  std::vector<size_t> champ(10 * n, n);
  for (size_t gi = 0; gi < start.size(); gi++) {
    size_t s0 = start[gi], s1 = gi + 1 < start.size() ? start[gi + 1] : n;
    if (face[order[s0]] >= 6) continue;
    for (int m = 0; m < 10; m++) {
      double least = keys[10 * s0 + m];
      for (size_t s = s0 + 1; s < s1; s++) least = minimum(least, keys[10 * s + m]);
      size_t first = n;
      for (size_t s = s0; s < s1 && first == n; s++)
        if (keys[10 * s + m] == least) first = s;
      if (first == n) throw nb::index_error("ground_undominated: a NaN key has no lowest row");
      for (size_t s = s0; s < s1; s++) champ[10 * s + m] = first;
    }
  }
  std::vector<int64_t> keep;
  for (size_t s = 0; s < n; s++) {
    bool dom = false;
    for (int m = 0; m < 10 && !dom && face[order[s]] < 6; m++) {
      size_t c = champ[10 * s + m];
      bool all_le = true, any_lt = false;
      for (int k = 0; k < 4; k++) {
        all_le = all_le && h[4 * c + k] <= h[4 * s + k];
        any_lt = any_lt || h[4 * c + k] < h[4 * s + k];
      }
      dom = all_le && (any_lt || c < s);
    }
    if (!dom) keep.push_back(int64_t(order[s]));
  }
  std::sort(keep.begin(), keep.end());
  return roto::to_array(keep, {keep.size()});
}

// Solver.FloorSamples.jacobians: per row the gradient g (3,) of its box distance times the point Jacobian of its
// sample at world offset r -> (n, nv), summed over the axes k with g_k != 0 of g_k (jacp_k + r_k2 jacr_k1 -
// r_k1 jacr_k2), (k, k1, k2) cyclic.
Out ground_jacobians(Stack jacp, Stack jacr, Ints bids, In<-1, 3> r, In<-1, 3> g) {
  size_t n = r.shape(0), nv = jacr.shape(2), nb = jacr.shape(0);
  if (bids.shape(0) != n || g.shape(0) != n || jacp.shape(0) != nb || jacp.shape(1) != 3 || jacr.shape(1) != 3 ||
      jacp.shape(2) != nv)
    throw nb::value_error("ground_jacobians: shapes differ");
  check_range(bids.data(), n, nb, "ground_jacobians: body id out of range");
  Out out = roto::new_array({n, nv});
  for (size_t i = 0; i < n; i++) {
    size_t b = size_t(bids.data()[i]);
    const double *Jp = jacp.data() + b * 3 * nv, *Jr = jacr.data() + b * 3 * nv, *ri = r.data() + 3 * i,
                 *gi = g.data() + 3 * i;
    for (size_t c = 0; c < nv; c++) {
      double v = 0.0;
      bool first = true;
      for (int k = 0; k < 3; k++) {
        if (gi[k] == 0.0) continue;
        int k1 = (k + 1) % 3, k2 = (k + 2) % 3;
        double t = gi[k] * ((Jp[k * nv + c] + ri[k2] * Jr[k1 * nv + c]) - ri[k1] * Jr[k2 * nv + c]);
        v = first ? t : v + t;
        first = false;
      }
      out.data()[i * nv + c] = v;
    }
  }
  return out;
}

}  // namespace

void bind_frame(nb::module_ &m) {
  using nb::arg;
  m.def("body_jacobians", &body_jacobians, arg("model"), arg("data"),
        "mj_jacBody of every body (model, data: MjModel._address, MjData._address) -> (jacp, jacr) (nbody, 3, nv).");
  m.def("huber", &huber, arg("r"), arg("w"), arg("delta"), "retarget.contacts.huber of 1-D r and w.");
  m.def("point_offsets", &point_offsets, arg("xmat"), arg("body_ids"), arg("local"), "kin.point_offsets.");
  m.def("point_jacobians", &point_jacobians, arg("jacp"), arg("jacr"), arg("body_ids"), arg("r"), arg("normal"),
        "kin.point_jacobians, or kin.normal_jacobians with normal (jacp unread).");
  m.def("ground_distance", &ground_distance, arg("boxes"), arg("x"), "ground.distance and ground.normal -> (d, g).");
  m.def("ground_query", &ground_query, arg("xpos"), arg("xmat"), arg("bodies"), arg("radius"), arg("body_pos"),
        arg("body_ids"), arg("local"), arg("boxes"), arg("reach"), arg("want").none(),
        "Solver.FloorSamples.heights -> (h, sample, box, d, g).");
  m.def("least_norm", &least_norm, arg("G"), arg("b"), "The least-norm d with G d >= b -> (d, conflict).");
  m.def("ground_undominated", &ground_undominated, arg("jacr"), arg("xmat"), arg("body_ids"), arg("local"),
        arg("idx"), arg("box"), arg("g"), arg("lx"), arg("ux"), "Solver.FloorSamples.undominated of two or more rows.");
  m.def("ground_jacobians", &ground_jacobians, arg("jacp"), arg("jacr"), arg("body_ids"), arg("r"), arg("g"),
        "Solver.FloorSamples.jacobians.");
}
