// The frame evaluation of the retargeting problem (retarget/solver.py, Solver.frame) and its pass over the frames of
// a clip on every core: tracking, ground and collision distances, contact rows and the rows of the step QP.
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <tuple>
#include <vector>

#include <Eigen/Dense>
#include <mujoco/mujoco.h>
#include <omp.h>

#include "bind.hpp"
#include "hull.hpp"

namespace {

using Eigen::Map;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Mat3 = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
using Row3 = Eigen::Matrix<double, 1, 3>;
using VecI = std::vector<int64_t>;
using roto::new_array;
using roto::to_array;

// ------------------------------------------------------------------------------------------- reading the settings
template <class T>
std::vector<T> vec(nb::handle h) {
  auto a = nb::cast<nb::ndarray<const T, nb::c_contig, nb::device::cpu>>(h);
  return std::vector<T>(a.data(), a.data() + a.size());
}
RowMat mat(nb::handle h, long cols) {
  std::vector<double> v = vec<double>(h);
  return Map<const RowMat>(v.data(), long(v.size()) / std::max(cols, 1L), cols);
}
VectorXd dvec(nb::handle h) {
  std::vector<double> v = vec<double>(h);
  return Map<const VectorXd>(v.data(), long(v.size()));
}
roto::Out arr(const double *p, std::initializer_list<size_t> shape) {
  roto::Out out = new_array(shape);
  std::copy_n(p, out.size(), out.data());
  return out;
}

// ------------------------------------------------------------------------------------------------------ kernels
// retarget.contacts.huber of one residual r with slope w -> value; gradient g and curvature c.
inline double huber(double r, double w, double delta, double &g, double &c) {
  const double a = std::fabs(r);
  if (a <= delta) {
    g = w * r / delta, c = w / delta;
    return w * r * r / (2.0 * delta);
  }
  g = r > 0 ? w : -w, c = w / a;
  return w * (a - 0.5 * delta);
}

// Signed distance d of the point p to the box b (lo, then hi) and its unit gradient g (roto.ground).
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
    if (e[k] > 0.0) s += e[k] * e[k];
  d = std::sqrt(s);
  for (int k = 0; k < 3; k++)
    if (e[k] > 0.0) g[k] = (up[k] ? e[k] : -e[k]) / d;
}

// u' J of the point at world offset r in a body with Jacobians Jp, Jr (3, nv): u' Jp + (r x u)' Jr -> out (nv).
inline void point_row(const double *Jp, const double *Jr, long nv, const Vector3d &r, const Vector3d &u, double *out) {
  const Vector3d c = r.cross(u);
  for (long j = 0; j < nv; j++)
    out[j] = u[0] * Jp[j] + u[1] * Jp[nv + j] + u[2] * Jp[2 * nv + j]
             + c[0] * Jr[j] + c[1] * Jr[nv + j] + c[2] * Jr[2 * nv + j];
}

// The distances of body pairs (collision.CollisionPairs): a broad phase of bounding spheres and boxes, then
// mj_geomDistance on the geom pairs it keeps.
struct PoseDist {
  double cutoff = -1.0;
  VectorXd dist, lower;
  Mat3 p1, p2;
};

struct PairSet {
  VecI a, b, pair, start, count, body;   // geom pairs (pair-major), and per body pair its geom pairs and bodies
  std::vector<char> swap;

  PairSet() = default;
  explicit PairSet(nb::dict s)
      : a(vec<int64_t>(s["gp_a"])), b(vec<int64_t>(s["gp_b"])), pair(vec<int64_t>(s["gp_pair"])),
        start(vec<int64_t>(s["gp_start"])), count(vec<int64_t>(s["gp_count"])), body(vec<int64_t>(s["body_pairs"])) {
    for (bool x : vec<bool>(s["gp_swap"])) swap.push_back(x);
  }
  size_t size() const { return start.size(); }

  static double box_gap(const double *xa, const double *Ra, const double *xb, const double *Rb, const double *ca,
                        const double *cb, const double *ha, const double *hb) {
    Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> A(Ra), B(Rb);
    Map<const Vector3d> Xa(xa), Xb(xb), Ca(ca), Cb(cb), Ha(ha), Hb(hb);
    const Vector3d t = (Xb + B * Cb) - (Xa + A * Ca);
    const Eigen::Matrix3d M = (A.transpose() * B).cwiseAbs();
    const Vector3d ga = (A.transpose() * t).cwiseAbs() - Ha - M * Hb, gb = (B.transpose() * t).cwiseAbs() - Hb
                                                                           - M.transpose() * Ha;
    return std::max(ga.maxCoeff(), gb.maxCoeff()) - 1e-9;
  }

  // The geom pairs j queried at the cutoff into out (sized), every body pair of j answered.
  void run(const mjModel *m, mjData *d, double cutoff, const VecI &j, PoseDist &out) const {
    const double *gx = d->geom_xpos, *gm = d->geom_xmat;
    std::vector<double> bound(j.size());
    std::vector<size_t> near;
    for (size_t k = 0; k < j.size(); k++) {
      const int64_t ga = a[j[k]], gb = b[j[k]];
      double lower = (Map<const Vector3d>(gx + 3 * ga) - Map<const Vector3d>(gx + 3 * gb)).norm() - m->geom_rbound[ga]
                     - m->geom_rbound[gb];
      if (lower < cutoff)
        lower = std::max(lower, box_gap(gx + 3 * ga, gm + 9 * ga, gx + 3 * gb, gm + 9 * gb, m->geom_aabb + 6 * ga,
                                        m->geom_aabb + 6 * gb, m->geom_aabb + 6 * ga + 3, m->geom_aabb + 6 * gb + 3));
      bound[k] = lower;
      const size_t at = size_t(pair[j[k]]);
      if (k == 0 || pair[j[k]] != pair[j[k - 1]]) {
        out.dist[at] = cutoff, out.lower[at] = INFINITY;
        out.p1.row(at).setZero(), out.p2.row(at).setZero();
      }
      out.lower[at] = std::min(out.lower[at], std::max(lower, cutoff));
      if (lower < cutoff) near.push_back(k);
    }
    std::stable_sort(near.begin(), near.end(), [&](size_t x, size_t y) {
      return pair[j[x]] != pair[j[y]] ? pair[j[x]] < pair[j[y]] : bound[x] < bound[y];
    });
    mjtNum ft[6];
    for (size_t k : near) {
      const int64_t jj = j[k];
      const size_t at = size_t(pair[jj]);
      double &cur = out.dist[at];
      if (bound[k] >= cur) continue;
      const int g1 = int(swap[jj] ? b[jj] : a[jj]), g2 = int(swap[jj] ? a[jj] : b[jj]);
      const double dd = mj_geomDistance(m, d, g1, g2, cur > 0.0 ? cur : cutoff, ft);
      if (dd < cur) {
        cur = dd;
        out.p1.row(at) = Map<const Row3>(swap[jj] ? ft + 3 : ft);
        out.p2.row(at) = Map<const Row3>(swap[jj] ? ft : ft + 3);
      }
    }
    for (size_t k = 0; k < j.size(); k++) {
      const size_t at = size_t(pair[j[k]]);
      if (out.dist[at] < cutoff) out.lower[at] = out.dist[at];
    }
  }

  // The pair distances of the pose of d at the cutoff; known: an earlier query of the same pose (or cutoff < 0).
  void query(const mjModel *m, mjData *d, double cutoff, const PoseDist &known, PoseDist &out) const {
    const long P = long(size());
    out.cutoff = cutoff;
    if (known.cutoff < 0.0) {
      out.dist.setConstant(P, cutoff), out.lower.setConstant(P, cutoff);
      out.p1.setZero(P, 3), out.p2.setZero(P, 3);
      VecI j(a.size());
      std::iota(j.begin(), j.end(), 0);
      run(m, d, cutoff, j, out);
      return;
    }
    out.dist = known.dist, out.lower = known.lower, out.p1 = known.p1, out.p2 = known.p2;
    if (known.cutoff >= cutoff) {
      for (long i = 0; i < P; i++)
        if (!(known.dist[i] < cutoff)) out.dist[i] = cutoff, out.p1.row(i).setZero(), out.p2.row(i).setZero();
      return;
    }
    VecI j;
    for (long i = 0; i < P; i++) {
      const bool capped = known.dist[i] >= known.cutoff;
      if (capped) out.dist[i] = cutoff;
      if (capped && known.lower[i] < cutoff)
        for (int64_t k = 0; k < count[i]; k++) j.push_back(start[i] + k);
    }
    if (!j.empty()) run(m, d, cutoff, j, out);
  }

  // d dist / dq of pair i of the query rec: u' (J_p2 - J_p1), zero at the cap -> out (nv).
  void gradient(const mjData *d, const double *jacp, const double *jacr, long nv, const PoseDist &rec, long i,
                double *out, double *tmp) const {
    std::fill_n(out, nv, 0.0);
    if (!(rec.dist[i] < rec.cutoff)) return;
    Vector3d u = rec.p2.row(i) - rec.p1.row(i);
    const double norm = u.norm();
    if (norm < 1e-12) return;
    u /= rec.dist[i] < 0 ? -norm : norm;
    const int64_t b1 = body[2 * i], b2 = body[2 * i + 1];
    point_row(jacp + b2 * 3 * nv, jacr + b2 * 3 * nv, nv,
              rec.p2.row(i).transpose() - Map<const Vector3d>(d->xpos + 3 * b2), u, out);
    point_row(jacp + b1 * 3 * nv, jacr + b1 * 3 * nv, nv,
              rec.p1.row(i).transpose() - Map<const Vector3d>(d->xpos + 3 * b1), u, tmp);
    for (long j = 0; j < nv; j++) out[j] -= tmp[j];
  }
};

// One frame's measures (Solver.frame) and, with Jacobians, its linearisation.
struct Frame {
  Mat3 p, r, n;                    // slot positions, offsets from the body origins, normals
  VectorXd h;                      // ground distance of every floor sample
  VecI gs, gp;                     // the (sample, box) pairs within reach
  std::vector<double> gd, gg;      // their distances and gradients (3 each)
  double point = 0, normal = 0, mesh = 0, gap = 0;
  PoseDist hull, coll;
  std::vector<double> jacp, jacr;  // (nbody, 3, nv)
  MatrixXd H;
  VectorXd g;
};

struct Ctx {
  mjData *d = nullptr;
  Frame f;
  std::vector<double> tmp, planes;
  Mat3 E, gap_n;                   // mesh residuals; per gap slot its row direction
  std::vector<double> gap_g, gap_c;   // per gap row its Huber gradient and curvature
  RowMat J, JE;
  std::vector<Eigen::Matrix<double, 6, 6>> M6;   // per body, the Gauss-Newton block of its slots
  std::vector<Eigen::Matrix<double, 6, 1>> g6;
};

class Engine {
 public:
  explicit Engine(nb::dict s) {
    m_ = reinterpret_cast<const mjModel *>(nb::cast<uintptr_t>(s["model"]));
    nv_ = m_->nv, T_ = nb::cast<int>(s["T"]);
    slot_bid_ = vec<int64_t>(s["slot_bid"]);
    K_ = long(slot_bid_.size());
    slot_local_ = mat(s["slot_local"], 3), slot_nlocal_ = mat(s["slot_nlocal"], 3);
    widx_ = vec<int64_t>(s["widx"]), nidx_ = vec<int64_t>(s["nidx"]);
    sqrtw_ = mat(s["sqrtw"], long(widx_.size()));
    sqrtwn_ = nb::cast<double>(s["sqrtwn"]);
    targets_ = mat(s["targets"], 3 * K_), ntargets_ = mat(s["normal_targets"], 3 * K_);
    w_damp_ = nb::cast<double>(s["w_damp"]);
    fs_bodies_ = vec<int64_t>(s["fs_bodies"]), fs_pos_ = vec<int64_t>(s["fs_body_pos"]);
    fs_bid_ = vec<int64_t>(s["fs_bid"]);
    fs_radius_ = dvec(s["fs_radius"]), fs_local_ = mat(s["fs_local"], 3), boxes_ = mat(s["ground"], 6);
    ground_margin_ = nb::cast<double>(s["ground_margin"]), ground_near_ = nb::cast<double>(s["ground_near"]);
    hull_ = PairSet(nb::cast<nb::dict>(s["hull"])), coll_ = PairSet(nb::cast<nb::dict>(s["coll"]));
    margin_ = dvec(s["margin"]), coll_near_ = nb::cast<double>(s["coll_near"]);
    mocap_ = vec<int64_t>(s["obj_mocap"]);
    obj_pos_ = mat(s["obj_pos"], 3), obj_quat_ = mat(s["obj_quat"], 4);
    nb::list cs = nb::cast<nb::list>(s["con_slots"]), ct = nb::cast<nb::list>(s["con_tangent"]),
             cn = nb::cast<nb::list>(s["con_tangent_next"]), cd = nb::cast<nb::list>(s["con_disp"]),
             cw = nb::cast<nb::list>(s["con_w"]), cf = nb::cast<nb::list>(s["con_full"]);
    for (size_t t = 0; t < cs.size(); t++) {
      con_slots_.push_back(vec<int64_t>(cs[t]));
      con_tan_.push_back(mat(ct[t], 3)), con_tan_next_.push_back(mat(cn[t], 3));
      con_disp_.push_back(dvec(cd[t])), con_w_.push_back(dvec(cw[t]));
      std::vector<char> full;
      for (bool x : vec<bool>(cf[t])) full.push_back(x);
      con_full_.push_back(full);
    }
    con_delta_ = nb::cast<double>(s["con_delta"]);
    w_mesh_ = nb::cast<double>(s["w_mesh"]);
    mesh_sel_ = vec<int64_t>(s["mesh_sel"]);
    for (nb::handle h : nb::cast<nb::list>(s["mesh"])) {
      nb::tuple L = nb::cast<nb::tuple>(h);
      mesh_.push_back({vec<int64_t>(L[0]), vec<int64_t>(L[1]), vec<double>(L[2])});
    }
    for (nb::handle h : nb::cast<nb::list>(s["gap"])) {
      nb::tuple g = nb::cast<nb::tuple>(h);
      gap_.push_back({vec<int64_t>(g[0]), vec<int64_t>(g[1]), vec<int64_t>(g[2]), vec<double>(g[3]), vec<double>(g[4]),
                      vec<double>(g[5])});
    }
    for (nb::handle h : nb::cast<nb::list>(s["calm"])) {
      nb::tuple o = nb::cast<nb::tuple>(h);
      calm_.push_back({vec<double>(o[0]), vec<double>(o[1]), vec<double>(o[2]), vec<double>(o[3]), vec<double>(o[4]),
                       mat(o[5], 3), mat(o[6], 9)});
    }
    prune_tol_ = nb::cast<double>(s["prune_tol"]);
    const int n = std::max(1, std::min(omp_get_max_threads(), nb::cast<int>(s["threads"])));
    ctx_.resize(size_t(n));
    for (Ctx &c : ctx_) c.d = mj_makeData(m_), c.tmp.resize(size_t(nv_));
    cache_.assign(size_t(T_), {});
  }
  ~Engine() {
    for (Ctx &c : ctx_) mj_deleteData(c.d);
  }
  Engine(const Engine &) = delete;

  // Solver.frame of pose q (nq) at frame t for Python: its arrays as a tuple.
  nb::tuple frame(int t, roto::In<-1> q, bool with_jac, double cutoff) {
    Ctx &c = ctx_[0];
    eval(c, t, q.data(), with_jac, cutoff);
    const Frame &f = c.f;
    const size_t K = size_t(K_), nv = size_t(nv_), nb_ = size_t(m_->nbody), n = f.gs.size(), P = coll_.size();
    nb::list out;
    out.append(arr(f.p.data(), {K, 3})), out.append(arr(f.r.data(), {K, 3})), out.append(arr(f.n.data(), {K, 3}));
    out.append(arr(f.h.data(), {size_t(f.h.size())}));
    out.append(to_array(f.gs, {n})), out.append(to_array(f.gp, {n}));
    out.append(to_array(f.gd, {n})), out.append(to_array(f.gg, {n, 3}));
    out.append(f.point), out.append(f.normal), out.append(f.mesh), out.append(f.gap);
    out.append(arr(f.hull.dist.data(), {hull_.size()})), out.append(arr(f.coll.dist.data(), {P}));
    if (with_jac) {
      VecI near = hull_near(f);
      RowMat hg(long(near.size()), nv_), grad(long(P), nv_);
      for (size_t i = 0; i < near.size(); i++)
        hull_.gradient(c.d, f.jacp.data(), f.jacr.data(), nv_, f.hull, near[i], hg.row(i).data(), c.tmp.data());
      for (size_t i = 0; i < P; i++)
        coll_.gradient(c.d, f.jacp.data(), f.jacr.data(), nv_, f.coll, long(i), grad.row(i).data(), c.tmp.data());
      out.append(to_array(near, {near.size()})), out.append(arr(hg.data(), {near.size(), nv}));
      out.append(arr(grad.data(), {P, nv}));
      out.append(arr(f.jacp.data(), {nb_, 3, nv})), out.append(arr(f.jacr.data(), {nb_, 3, nv}));
      out.append(arr(c.d->xmat, {nb_, 3, 3}));
      const RowMat H = f.H;
      out.append(arr(H.data(), {nv, nv})), out.append(arr(f.g.data(), {nv}));
    }
    return nb::tuple(out);
  }

  // Solver._pass over the poses q (T, nq): the terms of every frame and interval and, with Jacobians, the pieces of
  // every stage of the step QP at the trust region delta with the joint-range bounds lb, ub (T, nv).
  nb::dict pass(roto::In<-1, -1> q, bool with_jac, double delta, double cutoff, roto::In<-1, -1> lb,
                roto::In<-1, -1> ub) {
    const long T = long(q.shape(0)), nq = long(q.shape(1)), nv = nv_;
    if (T != T_ || nq != m_->nq) throw nb::value_error("Engine.pass: q is not (T, nq)");
    struct Out {
      double point, normal, mesh, gap, gsum, gmax, csum, cmax, cmin;
      RowMat Cg, Cc, conC, conD;
      VectorXd lg, lc, aP, aN, H, g;
      VecI sample, hull, covered, pairs;
    };
    std::vector<Out> o{size_t(T)};
    {
      nb::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 4) num_threads(int(ctx_.size()))
      for (long t = 0; t < T; t++) {
        Ctx &c = ctx_[size_t(omp_get_thread_num())];
        eval(c, int(t), q.data() + t * nq, with_jac, cutoff);
        const Frame &f = c.f;
        Out &x = o[size_t(t)];
        x.point = f.point, x.normal = f.normal, x.mesh = f.mesh, x.gap = f.gap;
        x.gsum = 0.0, x.gmax = 0.0;
        auto ground = [&](double h) {
          const double v = std::max(ground_margin_ - h, 0.0);
          x.gsum += v, x.gmax = std::max(x.gmax, v);
        };
        for (long i = 0; i < f.h.size(); i++) ground(f.h[i]);
        for (long i = 0; i < f.hull.dist.size(); i++) ground(f.hull.dist[i]);
        const VectorXd cv = (margin_ - f.coll.dist).cwiseMax(0.0);
        x.csum = cv.sum(), x.cmax = cv.maxCoeff(), x.cmin = f.coll.dist.minCoeff();
        // contact rows: the later side of the interval t-1 -> t and the earlier side of t -> t+1
        for (int side = 0; side < 2; side++) {
          const long k = side ? t - 1 : t;
          if (k < 0 || k >= T - 1) continue;
          const VecI &ks = con_slots_[size_t(k)];
          const RowMat &dirs = side ? con_tan_next_[size_t(k)] : con_tan_[size_t(k)];
          VectorXd &a = side ? x.aN : x.aP;
          RowMat &J = side ? x.conD : x.conC;
          a.resize(2 * long(ks.size()));
          if (with_jac) J.resize(2 * long(ks.size()), nv);
          for (size_t i = 0; i < ks.size(); i++)
            for (int e = 0; e < 2; e++) {
              const long row = 2 * long(i) + e;
              const Vector3d u = dirs.row(row);
              a[row] = u.dot(f.p.row(ks[i]));
              if (!with_jac) continue;
              const int64_t b = slot_bid_[size_t(ks[i])];
              point_row(f.jacp.data() + b * 3 * nv, f.jacr.data() + b * 3 * nv, nv, f.r.row(ks[i]).transpose(),
                        side ? u : Vector3d(-u), J.row(row).data());
            }
        }
        if (!with_jac) continue;
        x.H = Map<const VectorXd>(f.H.data(), nv * nv), x.g = f.g;
        // ground rows: the undominated sample pairs, then the hull pairs within reach
        VectorXd lx(nv), ux(nv);
        for (long j = 0; j < nv; j++) {
          const double l = lb.data()[t * nv + j], u = ub.data()[t * nv + j];
          double lo = std::max(l, -delta), hi = std::min(u, delta);
          const bool bad = lo > hi;
          if (bad && l > 0.0) hi = lo;
          if (bad && u < 0.0) lo = hi;
          lx[j] = lo, ux[j] = hi;
        }
        const size_t n = f.gs.size(), P = boxes_.rows();
        x.covered.resize(n);
        for (size_t i = 0; i < n; i++) x.covered[i] = f.gs[i] * int64_t(P) + f.gp[i];
        VecI idx = undominated(c, f, lx.data(), ux.data());
        VecI hn = hull_near(f);
        x.Cg.resize(long(idx.size() + hn.size()), nv), x.lg.resize(long(idx.size() + hn.size()));
        x.sample.clear();
        for (size_t i = 0; i < idx.size(); i++) {
          const int64_t s = f.gs[size_t(idx[i])], b = fs_bid_[size_t(s)];
          const Vector3d r = Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(c.d->xmat + 9 * b)
                             * fs_local_.row(s).transpose();
          point_row(f.jacp.data() + b * 3 * nv, f.jacr.data() + b * 3 * nv, nv, r,
                    Map<const Vector3d>(f.gg.data() + 3 * idx[i]), x.Cg.row(long(i)).data());
          x.lg[long(i)] = ground_margin_ - f.gd[size_t(idx[i])];
          x.sample.push_back(s), x.sample.push_back(f.gp[size_t(idx[i])]);
        }
        for (size_t i = 0; i < hn.size(); i++) {
          const long row = long(idx.size() + i);
          hull_.gradient(c.d, f.jacp.data(), f.jacr.data(), nv, f.hull, hn[i], x.Cg.row(row).data(), c.tmp.data());
          x.lg[row] = ground_margin_ - f.hull.dist[hn[i]];
        }
        x.hull = hn;
        // collision rows: the pairs within coll_near of their margin
        x.pairs.clear();
        for (long i = 0; i < margin_.size(); i++)
          if (f.coll.dist[i] < margin_[i] + coll_near_) x.pairs.push_back(i);
        x.Cc.resize(long(x.pairs.size()), nv), x.lc.resize(long(x.pairs.size()));
        for (size_t i = 0; i < x.pairs.size(); i++) {
          coll_.gradient(c.d, f.jacp.data(), f.jacr.data(), nv, f.coll, x.pairs[i], x.Cc.row(long(i)).data(),
                         c.tmp.data());
          x.lc[long(i)] = margin_[x.pairs[i]] - f.coll.dist[x.pairs[i]];
        }
      }
    }
    // ---- to Python: per-frame terms, the contact rows of every interval, the ragged rows with their offsets
    nb::dict out;
    auto column = [&](const char *name, double Out::*field) {
      roto::Out a = new_array({size_t(T)});
      for (long t = 0; t < T; t++) a.data()[t] = o[size_t(t)].*field;
      out[name] = a;
    };
    column("point", &Out::point), column("normal", &Out::normal), column("ground_sum", &Out::gsum);
    column("mesh", &Out::mesh), column("gap", &Out::gap);
    column("ground_max", &Out::gmax), column("coll_sum", &Out::csum), column("coll_max", &Out::cmax);
    column("coll_min", &Out::cmin);
    size_t nc = 0;
    for (long t = 0; t + 1 < T; t++) nc += size_t(con_w_[size_t(t)].size());
    roto::Out csum = new_array({size_t(std::max(T - 1, 0L))}), cmax = new_array({size_t(std::max(T - 1, 0L))}),
              ccost = new_array({size_t(std::max(T - 1, 0L))}), cgrad = new_array({nc}), ccurv = new_array({nc});
    auto off = [&](auto count) {
      nb::ndarray<nb::numpy, int64_t> a = new_array<int64_t>({size_t(T) + 1});
      a.data()[0] = 0;
      for (long t = 0; t < T; t++) a.data()[t + 1] = a.data()[t] + int64_t(count(t));
      return a;
    };
    auto con_n = [&](long t) { return t + 1 < T ? con_w_[size_t(t)].size() : 0; };
    auto con_off = off(con_n);
    for (long t = 0; t + 1 < T; t++) {
      const VectorXd &w = con_w_[size_t(t)];
      double s = 0.0, mx = 0.0, cost = 0.0;
      for (long i = 0; i < w.size(); i++) {
        const double r = con_disp_[size_t(t)][i] - (o[size_t(t + 1)].aN[i] - o[size_t(t)].aP[i]);
        const long at = con_off.data()[t] + i;
        cost += huber(r, w[i], con_delta_, cgrad.data()[at], ccurv.data()[at]);
        s += std::fabs(r);
        if (con_full_[size_t(t)][size_t(i)]) mx = std::max(mx, std::fabs(r));
      }
      csum.data()[t] = s, cmax.data()[t] = mx, ccost.data()[t] = cost;
    }
    out["contact_sum"] = csum, out["contact_max"] = cmax, out["contact_cost"] = ccost;
    if (!with_jac) return out;
    const size_t n = size_t(nv);
    auto rows = [&](const char *name, auto get, auto count, size_t width) {
      auto offs = off(count);
      roto::Out a = width ? new_array({size_t(offs.data()[T]), width}) : new_array({size_t(offs.data()[T])});
      for (long t = 0; t < T; t++) std::copy_n(get(t), size_t(count(t)) * std::max(width, size_t(1)),
                                               a.data() + size_t(offs.data()[t]) * std::max(width, size_t(1)));
      out[name] = a;
      return offs;
    };
    auto ints = [&](const char *name, VecI Out::*field, size_t width) {
      size_t total = 0;
      for (long t = 0; t < T; t++) total += (o[size_t(t)].*field).size();
      nb::ndarray<nb::numpy, int64_t> a = width > 1 ? new_array<int64_t>({total / width, width})
                                                    : new_array<int64_t>({total});
      size_t at = 0;
      for (long t = 0; t < T; t++) at = size_t(std::copy((o[size_t(t)].*field).begin(), (o[size_t(t)].*field).end(),
                                                         a.data() + at) - a.data());
      out[name] = a;
    };
    rows("H", [&](long t) { return o[size_t(t)].H.data(); }, [&](long) { return 1; }, n * n);
    rows("g", [&](long t) { return o[size_t(t)].g.data(); }, [&](long) { return 1; }, n);
    out["ground_off"] = rows("C_ground", [&](long t) { return o[size_t(t)].Cg.data(); },
                             [&](long t) { return o[size_t(t)].lg.size(); }, n);
    rows("l_ground", [&](long t) { return o[size_t(t)].lg.data(); }, [&](long t) { return o[size_t(t)].lg.size(); }, 0);
    out["coll_off"] = rows("C_coll", [&](long t) { return o[size_t(t)].Cc.data(); },
                           [&](long t) { return o[size_t(t)].lc.size(); }, n);
    rows("l_coll", [&](long t) { return o[size_t(t)].lc.data(); }, [&](long t) { return o[size_t(t)].lc.size(); }, 0);
    out["con_off"] = con_off;
    rows("con_C", [&](long t) { return o[size_t(t)].conC.data(); }, con_n, n);
    rows("con_D", [&](long t) { return t + 1 < T ? o[size_t(t + 1)].conD.data() : nullptr; }, con_n, n);
    out["con_grad"] = cgrad, out["con_curv"] = ccurv;
    ints("sample", &Out::sample, 2), ints("pair", &Out::pairs, 1), ints("hull", &Out::hull, 1);
    ints("covered", &Out::covered, 1);
    out["sample_off"] = off([&](long t) { return o[size_t(t)].sample.size() / 2; });
    out["hull_off"] = off([&](long t) { return o[size_t(t)].hull.size(); });
    out["covered_off"] = off([&](long t) { return o[size_t(t)].covered.size(); });
    return out;
  }

 private:
  VecI hull_near(const Frame &f) const {
    VecI out;
    for (long i = 0; i < f.hull.dist.size(); i++)
      if (f.hull.dist[i] < ground_margin_ + ground_near_) out.push_back(i);
    return out;
  }

  // The measures of pose q at frame t into c.f; collision queries stop at the cutoff.
  void eval(Ctx &c, int t, const double *q, bool with_jac, double cutoff) {
    mjData *d = c.d;
    Frame &f = c.f;
    const long nv = nv_, nb_ = m_->nbody;
    for (size_t i = 0; i < mocap_.size(); i++) {
      std::copy_n(obj_pos_.row(long(i) * T_ + t).data(), 3, d->mocap_pos + 3 * mocap_[i]);
      std::copy_n(obj_quat_.row(long(i) * T_ + t).data(), 4, d->mocap_quat + 4 * mocap_[i]);
    }
    std::copy_n(q, m_->nq, d->qpos);
    mj_kinematics(m_, d);
    mj_comPos(m_, d);
    auto R = [&](int64_t b) { return Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(d->xmat + 9 * b); };
    // slots
    f.p.resize(K_, 3), f.r.resize(K_, 3), f.n.resize(K_, 3);
    for (long k = 0; k < K_; k++) {
      const int64_t b = slot_bid_[size_t(k)];
      f.r.row(k) = (R(b) * slot_local_.row(k).transpose()).transpose();
      f.p.row(k) = Map<const Row3>(d->xpos + 3 * b) + f.r.row(k);
      f.n.row(k) = (R(b) * slot_nlocal_.row(k).transpose()).transpose();
    }
    const auto sw = sqrtw_.row(sqrtw_.rows() > 1 ? t : 0);
    Map<const Mat3> tg(targets_.row(t).data(), K_, 3), tn(ntargets_.row(t).data(), K_, 3);
    // tracking cost and, per body, the 6 x 6 Gauss-Newton blocks of its slots in (translation, rotation)
    const bool jac = with_jac;
    auto &M6 = c.M6;
    auto &g6 = c.g6;
    if (jac) {
      M6.assign(size_t(nb_), Eigen::Matrix<double, 6, 6>::Zero());
      g6.assign(size_t(nb_), Eigen::Matrix<double, 6, 1>::Zero());
    }
    auto skew = [](const Vector3d &v) {
      Eigen::Matrix3d S;
      S << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
      return S;
    };
    f.point = 0.0, f.normal = 0.0;
    for (size_t i = 0; i < widx_.size(); i++) {
      const long k = widx_[i];
      const double w = sw[long(i)] * sw[long(i)];
      const Vector3d e = f.p.row(k) - tg.row(k), r = f.r.row(k);
      f.point += 0.5 * w * e.squaredNorm();
      if (!jac) continue;
      const int64_t b = slot_bid_[size_t(k)];
      const Eigen::Matrix3d S = skew(r);
      M6[size_t(b)].topLeftCorner<3, 3>().diagonal().array() += w;
      M6[size_t(b)].topRightCorner<3, 3>() -= w * S;
      M6[size_t(b)].bottomRightCorner<3, 3>() += w * (r.squaredNorm() * Eigen::Matrix3d::Identity() - r * r.transpose());
      g6[size_t(b)].head<3>() += w * e, g6[size_t(b)].tail<3>() += w * r.cross(e);
    }
    const double wn = sqrtwn_ * sqrtwn_;
    for (size_t i = 0; i < nidx_.size(); i++) {
      const long k = nidx_[i];
      const Vector3d e = f.n.row(k) - tn.row(k), n = f.n.row(k);
      f.normal += 0.5 * wn * e.squaredNorm();
      if (!jac) continue;
      const int64_t b = slot_bid_[size_t(k)];
      M6[size_t(b)].bottomRightCorner<3, 3>() += wn * (n.squaredNorm() * Eigen::Matrix3d::Identity() - n * n.transpose());
      g6[size_t(b)].tail<3>() += wn * n.cross(e);
    }
    // interaction mesh: E = L (p - target) over its slots
    f.mesh = 0.0;
    if (w_mesh_ > 0.0) {
      const Csr &L = mesh_[size_t(t)];
      const long R = long(L.ptr.size()) - 1;
      c.E.resize(R, 3);
      for (long r = 0; r < R; r++) {
        Row3 e = Row3::Zero();
        for (int64_t k = L.ptr[size_t(r)]; k < L.ptr[size_t(r) + 1]; k++) {
          const int64_t j = mesh_sel_[size_t(L.idx[size_t(k)])];
          e += L.val[size_t(k)] * (f.p.row(j) - tg.row(j));
        }
        c.E.row(r) = e;
      }
      f.mesh = 0.5 * w_mesh_ * c.E.squaredNorm();
    }
    // gap rows (objects.gap_cost): per entry one row over its slots (ground) or one row per slot (object)
    f.gap = 0.0;
    if (!gap_.empty()) {
      const Gap &G = gap_[size_t(t)];
      c.gap_n.resize(long(G.slot.size()), 3);
      c.gap_g.clear(), c.gap_c.clear();
      for (size_t e = 0; e < G.obj.size(); e++) {
        const size_t k0 = size_t(G.off[e]), k1 = size_t(G.off[e + 1]);
        double hg, hc;
        if (G.obj[e] < 0) {
          double dist = 0.0;
          for (size_t k = k0; k < k1; k++) {
            double best = INFINITY, dd, g[3], gb[3] = {0, 0, 0};
            for (long b = 0; b < boxes_.rows(); b++) {
              box_distance(f.p.row(G.slot[k]).data(), boxes_.row(b).data(), dd, g);
              if (dd < best) best = dd, std::copy_n(g, 3, gb);
            }
            dist += G.coef[k] * best;
            c.gap_n.row(long(k)) = G.coef[k] * Map<const Row3>(gb);
          }
          f.gap += huber(dist - G.target[k0], G.w[k0], con_delta_, hg, hc);
          c.gap_g.push_back(hg), c.gap_c.push_back(hc);
          continue;
        }
        const Calm &o = calm_[size_t(G.obj[e])];
        Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> Ro(o.rot.row(t).data());
        c.planes.resize(o.off.size());
        for (size_t k = k0; k < k1; k++) {
          const Vector3d x = Ro.transpose() * (f.p.row(G.slot[k]) - o.pos.row(t)).transpose();
          double nl[3];
          const double dist = roto::hull_distance(x.data(), o.off.size(), o.nrm.data(), o.off.data(), o.tri.data(),
                                                  o.centre.data(), o.radius.data(), INFINITY, prune_tol_,
                                                  c.planes.data(), nl);
          c.gap_n.row(long(k)) = (Ro * Map<const Vector3d>(nl)).transpose();
          f.gap += huber(dist - G.target[k], G.w[k], con_delta_, hg, hc);
          c.gap_g.push_back(hg), c.gap_c.push_back(hc);
        }
      }
    }
    // ground: floor samples and hull pairs within reach
    const double reach = ground_margin_ + ground_near_;
    ground_query(d, reach, f);
    hull_.query(m_, d, reach, PoseDist(), f.hull);
    // collision pairs, from the kept queries of this frame's poses
    auto &kept = cache_[size_t(t)];
    Map<const VectorXd> qv(q, m_->nq);
    int hit = -1;
    for (int i = 0; i < 2; i++)
      if (kept[size_t(i)].q.size() == qv.size() && kept[size_t(i)].q == qv) hit = i;
    coll_.query(m_, d, cutoff, hit < 0 ? PoseDist() : kept[size_t(hit)].rec, f.coll);
    if (hit < 0) {
      std::swap(kept[0], kept[1]);
      kept[0].q = qv, kept[0].rec = f.coll;
    } else {
      if (f.coll.cutoff > kept[size_t(hit)].rec.cutoff) kept[size_t(hit)].rec = f.coll;
      if (hit == 1) std::swap(kept[0], kept[1]);
    }
    if (!jac) return;
    f.jacp.assign(size_t(nb_ * 3 * nv), 0.0), f.jacr.assign(size_t(nb_ * 3 * nv), 0.0);
    for (int b = 1; b < nb_; b++) mj_jacBody(m_, d, f.jacp.data() + b * 3 * nv, f.jacr.data() + b * 3 * nv, b);
    f.H = w_damp_ * MatrixXd::Identity(nv, nv);
    f.g = VectorXd::Zero(nv);
    RowMat J6(6, nv);
    for (int b = 1; b < nb_; b++) {
      if (M6[size_t(b)].isZero(0.0)) continue;
      M6[size_t(b)].bottomLeftCorner<3, 3>() = M6[size_t(b)].topRightCorner<3, 3>().transpose();
      J6.topRows(3) = Map<const RowMat>(f.jacp.data() + b * 3 * nv, 3, nv);
      J6.bottomRows(3) = Map<const RowMat>(f.jacr.data() + b * 3 * nv, 3, nv);
      f.H.noalias() += J6.transpose() * (M6[size_t(b)] * J6);
      f.g.noalias() += J6.transpose() * g6[size_t(b)];
    }
    auto slot_row = [&](long k, const Vector3d &u, double *out) {
      const int64_t b = slot_bid_[size_t(k)];
      point_row(f.jacp.data() + b * 3 * nv, f.jacr.data() + b * 3 * nv, nv, f.r.row(k).transpose(), u, out);
    };
    if (w_mesh_ > 0.0) {   // Gauss-Newton model of the mesh energy: E(dq) = E + L J dq
      const Csr &L = mesh_[size_t(t)];
      const long M = long(mesh_sel_.size()), R = long(L.ptr.size()) - 1;
      c.J.resize(3 * M, nv), c.JE.setZero(3 * R, nv);
      for (long j = 0; j < M; j++)
        for (int a = 0; a < 3; a++) slot_row(mesh_sel_[size_t(j)], Vector3d::Unit(a), c.J.row(3 * j + a).data());
      for (long r = 0; r < R; r++)
        for (int64_t k = L.ptr[size_t(r)]; k < L.ptr[size_t(r) + 1]; k++)
          c.JE.middleRows(3 * r, 3).noalias() += L.val[size_t(k)] * c.J.middleRows(3 * L.idx[size_t(k)], 3);
      f.H.noalias() += w_mesh_ * (c.JE.transpose() * c.JE);
      f.g.noalias() += w_mesh_ * (c.JE.transpose() * Map<const VectorXd>(c.E.data(), 3 * R));
    }
    if (!gap_.empty() && !c.gap_g.empty()) {   // Huber model of the gap rows, as the contact rows
      const Gap &G = gap_[size_t(t)];
      c.J.setZero(long(c.gap_g.size()), nv);
      long row = 0;
      for (size_t e = 0; e < G.obj.size(); e++)
        for (int64_t k = G.off[e]; k < G.off[e + 1]; k++) {
          slot_row(G.slot[size_t(k)], c.gap_n.row(k).transpose(), c.tmp.data());
          c.J.row(row) += Map<const Eigen::RowVectorXd>(c.tmp.data(), nv);
          if (G.obj[e] >= 0 || k + 1 == G.off[e + 1]) row++;
        }
      Map<const VectorXd> hg(c.gap_g.data(), row), hc(c.gap_c.data(), row);
      f.H.noalias() += c.J.transpose() * (hc.asDiagonal() * c.J);
      f.g.noalias() += c.J.transpose() * hg;
    }
  }

  // Solver.FloorSamples.heights: the ground distance of every floor sample (the bound of its body when the body is
  // beyond reach) and the (sample, box) pairs under reach.
  void ground_query(const mjData *d, double reach, Frame &f) const {
    const size_t B = fs_bodies_.size(), N = fs_bid_.size(), P = size_t(boxes_.rows());
    std::vector<double> low(B);
    for (size_t i = 0; i < B; i++) {
      double dmin = INFINITY, dd, g[3];
      for (size_t p = 0; p < P; p++) {
        box_distance(d->xpos + 3 * fs_bodies_[i], boxes_.row(long(p)).data(), dd, g);
        dmin = std::min(dmin, dd);
      }
      low[i] = dmin - fs_radius_[long(i)];
    }
    f.h.resize(long(N));
    f.gs.clear(), f.gp.clear(), f.gd.clear(), f.gg.clear();
    for (size_t s = 0; s < N; s++) {
      const size_t k = size_t(fs_pos_[s]);
      if (!(low[k] < reach)) {
        f.h[long(s)] = low[k];
        continue;
      }
      const int64_t b = fs_bid_[s];
      const Vector3d x = Map<const Vector3d>(d->xpos + 3 * b)
                         + Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(d->xmat + 9 * b)
                           * fs_local_.row(long(s)).transpose();
      double hmin = INFINITY, dd, g[3];
      for (size_t p = 0; p < P; p++) {
        box_distance(x.data(), boxes_.row(long(p)).data(), dd, g);
        hmin = std::min(hmin, dd);
        if (dd < reach) {
          f.gs.push_back(int64_t(s)), f.gp.push_back(int64_t(p)), f.gd.push_back(dd);
          f.gg.insert(f.gg.end(), g, g + 3);
        }
      }
      f.h[long(s)] = hmin;
    }
  }

  // Solver.FloorSamples.undominated: the pairs of f that no other pair of the same body, box and face dominates over
  // the step box [lx, ux] -> their positions, ascending (cpp/frame.cpp, ground_undominated).
  VecI undominated(const Ctx &c, const Frame &f, const double *lx, const double *ux) const {
    const size_t n = f.gs.size(), nv = size_t(nv_);
    VecI keep;
    if (n < 2) {
      for (size_t i = 0; i < n; i++) keep.push_back(int64_t(i));
      return keep;
    }
    std::vector<int64_t> face(n);
    for (size_t i = 0; i < n; i++) {
      const double *gi = f.gg.data() + 3 * i;
      int nz = 0, k = 0;
      for (int a = 0; a < 3; a++)
        if (gi[a] != 0.0) nz++, k = a;
      face[i] = nz == 1 && std::fabs(gi[k]) == 1.0 ? 2 * k + (gi[k] < 0.0) : 6 + int64_t(i);
    }
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    auto key = [&](size_t i) { return std::make_tuple(fs_bid_[size_t(f.gs[i])], f.gp[i], face[i]); };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return key(a) < key(b); });
    std::vector<double> h(4 * n), keys(10 * n);
    std::vector<size_t> seg(n), start;
    for (size_t i = 0; i < n; i++) {
      if (i == 0 || key(order[i]) != key(order[i - 1])) start.push_back(i);
      seg[i] = start.size() - 1;
    }
    double U[2] = {0, 0}, W[2] = {0, 0};
    for (size_t i = 0; i < n; i++) {
      const int64_t fc = face[order[i]];
      if (fc >= 6) continue;
      const int k = int(fc / 2), k1 = (k + 1) % 3, k2 = (k + 2) % 3;
      const double s = fc % 2 ? -1.0 : 1.0;
      const int64_t sample = f.gs[order[i]], b = fs_bid_[size_t(sample)];
      if (start[seg[i]] == i)
        for (int e = 0; e < 2; e++) {
          const double *j = f.jacr.data() + (size_t(b) * 3 + size_t(e == 0 ? k1 : k2)) * nv;
          double lo = 0.0, hi = 0.0;
          for (size_t m = 0; m < nv; m++) {
            const double p = j[m] * lx[m], q = j[m] * ux[m];
            lo += std::min(p, q), hi += std::max(p, q);
          }
          (e == 0 ? U : W)[0] = lo, (e == 0 ? U : W)[1] = hi;
        }
      const Vector3d r = Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(c.d->xmat + 9 * b)
                         * fs_local_.row(sample).transpose();
      const double ra = s * r[k], rb = s * r[k2], rc = s * r[k1];
      double *hs = h.data() + 4 * i, *ks = keys.data() + 10 * i;
      for (int u = 0; u < 2; u++)
        for (int w = 0; w < 2; w++) hs[2 * u + w] = (ra + rb * U[u]) - rc * W[w];
      const int ea[4] = {0, 1, 3, 2}, eb[4] = {1, 3, 2, 0};
      for (int m = 0; m < 4; m++) ks[m] = hs[m], ks[4 + m] = 0.5 * (hs[ea[m]] + hs[eb[m]]);
      ks[8] = (hs[0] + hs[1] + hs[2] + hs[3]) / 4.0;
      ks[9] = std::max(std::max(hs[0], hs[1]), std::max(hs[2], hs[3]));
    }
    std::vector<size_t> champ(10 * n, n);
    for (size_t gi = 0; gi < start.size(); gi++) {
      const size_t s0 = start[gi], s1 = gi + 1 < start.size() ? start[gi + 1] : n;
      if (face[order[s0]] >= 6) continue;
      for (int m = 0; m < 10; m++) {
        size_t first = s0;
        for (size_t s = s0 + 1; s < s1; s++)
          if (keys[10 * s + m] < keys[10 * first + m]) first = s;
        for (size_t s = s0; s < s1; s++) champ[10 * s + m] = first;
      }
    }
    for (size_t s = 0; s < n; s++) {
      bool dom = false;
      for (int m = 0; m < 10 && !dom && face[order[s]] < 6; m++) {
        const size_t ch = champ[10 * s + m];
        bool all_le = true, any_lt = false;
        for (int k = 0; k < 4; k++) {
          all_le = all_le && h[4 * ch + k] <= h[4 * s + k];
          any_lt = any_lt || h[4 * ch + k] < h[4 * s + k];
        }
        dom = all_le && (any_lt || ch < s);
      }
      if (!dom) keep.push_back(int64_t(order[s]));
    }
    std::sort(keep.begin(), keep.end());
    return keep;
  }

  struct Csr {
    VecI ptr, idx;
    std::vector<double> val;
  };
  struct Gap {   // the gap rows of a frame: per entry its object (-1: the ground) and slots off[e] .. off[e + 1]
    VecI obj, off, slot;
    std::vector<double> w, target, coef;
  };
  struct Calm {   // an object at its filtered poses: the faces of its hull, pos (T, 3), rot (T, 9)
    std::vector<double> nrm, off, tri, centre, radius;
    RowMat pos, rot;
  };
  struct Kept {
    VectorXd q;
    PoseDist rec;
  };

  const mjModel *m_ = nullptr;
  long nv_ = 0, T_ = 0, K_ = 0;
  VecI slot_bid_, widx_, nidx_, fs_bodies_, fs_pos_, fs_bid_, mocap_;
  Mat3 slot_local_, slot_nlocal_, fs_local_;
  RowMat sqrtw_, targets_, ntargets_, boxes_, obj_pos_, obj_quat_;
  VectorXd fs_radius_, margin_;
  double sqrtwn_ = 0, w_damp_ = 0, ground_margin_ = 0, ground_near_ = 0, coll_near_ = 0, con_delta_ = 0;
  PairSet hull_, coll_;
  std::vector<VecI> con_slots_;
  std::vector<RowMat> con_tan_, con_tan_next_;
  std::vector<VectorXd> con_disp_, con_w_;
  std::vector<std::vector<char>> con_full_;
  double w_mesh_ = 0, prune_tol_ = 0;
  VecI mesh_sel_;
  std::vector<Csr> mesh_;
  std::vector<Gap> gap_;
  std::vector<Calm> calm_;
  std::vector<Ctx> ctx_;
  std::vector<std::array<Kept, 2>> cache_;
};

}  // namespace

void bind_engine(nb::module_ &m) {
  nb::class_<Engine>(m, "Engine")
      .def(nb::init<nb::dict>())
      .def("frame", &Engine::frame)
      .def("pass_", &Engine::pass);
}
