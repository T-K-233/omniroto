// The engine of the solver (retarget/solver.py, retarget/warm.py): the frame evaluation and its pass over the frames
// of a clip on every core (tracking, ground and collision distances, contact rows), the stages of the step QPs, the
// trials of the line search, the frame problems of the warm start and the root shift out of the ground; and the
// bindings of the step QP (qp.hpp), the hull distance (hull.hpp) and the pair distances by themselves.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <Eigen/Dense>
#include <mujoco/mujoco.h>
#include <nanobind/stl/string.h>
#include <omp.h>

#include "bind.hpp"
#include "hull.hpp"
#include "least_norm.hpp"
#include "qp.hpp"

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

  // The distances of the pairs only, at any distance, into out.
  void query_pairs(const mjModel *m, mjData *d, const VecI &pairs, PoseDist &out) const {
    const long P = long(size());
    out.cutoff = INFINITY;
    out.dist.setConstant(P, INFINITY), out.lower.setConstant(P, INFINITY);
    out.p1.setZero(P, 3), out.p2.setZero(P, 3);
    VecI j, sorted = pairs;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    for (int64_t i : sorted)
      for (int64_t k = 0; k < count[size_t(i)]; k++) j.push_back(start[size_t(i)] + k);
    if (!j.empty()) run(m, d, INFINITY, j, out);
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

struct Kept {   // a collision query of the pose q
  VectorXd q;
  PoseDist rec;
};

struct Ctx {
  mjData *d = nullptr;
  Frame f;
  roto::BandQp qp;
  std::vector<roto::QpStage> qs;
  roto::QpOut out;
  VectorXd v, vsum;
  long n_qp = 0, n_fail = 0, qp_iters = 0;
  double sec[8] = {0, 0, 0, 0, 0, 0, 0, 0};   // seconds in the parts of the frame evaluation and in the frame QP
  std::array<Kept, 2> scratch;
  std::vector<double> tmp, off;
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
    body_dofs_.assign(size_t(m_->nbody), {});
    for (int j = 0; j < m_->nv; j++)   // a dof moves its body and the bodies under it
      for (int b = 1; b < m_->nbody; b++)
        for (int a = b; a > 0; a = m_->body_parentid[a])
          if (a == m_->dof_bodyid[j]) body_dofs_[size_t(b)].push_back(j);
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
      calm_.push_back({roto::HullTree(vec<double>(o[0]), vec<double>(o[1]), vec<double>(o[2])), mat(o[3], 3),
                       mat(o[4], 9), roto::HullCells()});
      calm_.back().cells = roto::HullCells(calm_.back().hull);
    }
    set_threads(nb::cast<int>(s["threads"]));
    cache_.assign(size_t(T_), {});
    hinge_q_ = vec<int64_t>(s["hinge_qpos"]), hinge_d_ = vec<int64_t>(s["hinge_dof"]);
    hinge_lo_ = dvec(s["hinge_lo"]), hinge_hi_ = dvec(s["hinge_hi"]), vmax_ = dvec(s["vmax_frame"]);
    ten_b_ = dvec(s["ten_b"]), lam_ = dvec(s["lam"]);
    ten_A_ = mat(s["ten_A"], nv_), ten_Ah_ = mat(s["ten_Ah"], long(hinge_q_.size()));
    w_coll_ = nb::cast<double>(s["w_coll"]), coll_margin_ = nb::cast<double>(s["coll_margin"]);
    distmax_ = nb::cast<double>(s["distmax"]);
    hull_box_ = vec<int64_t>(s["hull_box"]), robot_geom_ = vec<int64_t>(s["robot_geoms"]);
    nb::dict k = nb::cast<nb::dict>(s["constants"]);
    auto num = [&](const char *name) { return nb::cast<double>(k[name]); };
    k_ = {num("DELTA_MAX"), num("DELTA_MIN"), num("FTOL"), num("HARD_TOL"), num("STEP_TOL"), num("RAISE_TOL"),
          num("WARM_VEL"), num("HARD_W"), num("ROW_INSET"), num("CLIP_REACH"), num("SHIFT_TOL"),
          int(num("WARM_ITER")), int(num("RESTORE_ROUNDS")), vec<double>(k["LINE_SEARCH_ALPHAS"])};
  }
  // The threads of the later calls; the result does not depend on them. A context per thread, kept once made (each
  // with its own mjData), so a solve can take more threads between its calls.
  void set_threads(int n) {
    threads_ = std::max(1, n);
    for (size_t i = ctx_.size(); i < size_t(threads_); i++) {
      ctx_.emplace_back();
      ctx_.back().d = mj_makeData(m_), ctx_.back().tmp.resize(size_t(12 * nv_));   // a row and its scratch, or two blocks of six rows
    }
  }

  ~Engine() {
    for (Ctx &c : ctx_) mj_deleteData(c.d);
  }
  Engine(const Engine &) = delete;

  // Solver.frame of pose q (nq) at frame t for Python: its arrays as a tuple.
  nb::tuple frame(int t, roto::In<-1> q, bool with_jac, double cutoff) {
    Ctx &c = ctx_[0];
    eval(c, t, q.data(), with_jac, cutoff, cache_[size_t(t)]);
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
      const RowMat H = f.H.selfadjointView<Eigen::Lower>();
      out.append(arr(H.data(), {nv, nv})), out.append(arr(f.g.data(), {nv}));
    }
    return nb::tuple(out);
  }

  // ------------------------------------------------------------------------------------------------- the SQP
  // Solver.assemble: the terms of the poses q (T, nq) and the stages of the step QP at the trust region delta, kept
  // here (step_qp, add_missed, add_trial_rows, correct, stages).
  nb::dict assemble(roto::In<-1, -1> q, double delta) {
    check(q);
    Terms tm;
    {
      nb::gil_scoped_release release;
      tm = run_pass(q.data(), true, delta, coll_margin_ + coll_near_);
    }
    return to_dict(tm);
  }

  // Solver.evaluate: the terms of the poses q (T, nq); collision queries stop at the cutoff.
  nb::dict evaluate(roto::In<-1, -1> q, double cutoff) {
    check(q);
    Terms tm;
    {
      nb::gil_scoped_release release;
      tm = run_pass(q.data(), false, 0.0, cutoff);
    }
    return to_dict(tm);
  }

  // The step QP of the stages at the trust region delta (soc: of the stages of correct) -> (dq (T, nv), status,
  // iterations, predicted decrease, slope in delta, note).
  nb::tuple step_qp(double delta, bool soc) {
    const std::vector<Stage> &st = soc ? soc_ : lin_;
    const long T = T_, nv = nv_;
    roto::Out dq = new_array({size_t(T), size_t(nv)});
    double pred = 0.0, slope = 0.0;
    {
      nb::gil_scoped_release release;
      qs_.resize(size_t(T));
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads_)
      for (long t = 0; t < T; t++) {
        const Stage &s = st[size_t(t)];
        roto::QpStage &o = qs_[size_t(t)];
        to_qp(s, delta, o);
        o.conC = s.conC, o.conD = s.conD, o.cgrad = s.cgrad, o.ccurv = s.ccurv, o.vlo = s.vlo, o.vhi = s.vhi;
      }
      const double t0 = omp_get_wtime();
      qp_.threads = threads_;
      qp_.solve(qs_, T > 2 ? &lam_ : nullptr, T > 2 ? &c_ : nullptr, hinge_d_, roto::QpArgs(), out_);
      sec_qp_ += omp_get_wtime() - t0;
      if (out_.status == 0) {
        Map<const RowMat> x(out_.x.data(), T, nv);
        double m = 0.0;   // ocp.model_decrease
        for (long t = 0; t < T; t++) {
          const Stage &s = st[size_t(t)];
          const VectorXd xt = x.row(t);
          m += 0.5 * xt.dot(s.H.selfadjointView<Eigen::Lower>() * xt) + s.g.dot(xt);
          if (t > 0 && t + 1 < T) {
            const VectorXd a = c_.row(t) + x.row(t + 1) - 2.0 * x.row(t) + x.row(t - 1);
            m += 0.5 * lam_.dot(a.cwiseAbs2() - c_.row(t).transpose().cwiseAbs2());
          }
          if (s.cgrad.size()) {
            const VectorXd a = s.conC * xt + s.conD * x.row(t + 1).transpose();
            m += 0.5 * s.ccurv.dot(a.cwiseAbs2()) - s.cgrad.dot(a);
          }
          for (long i = 0; i < s.Cc.rows(); i++)
            m += s.wc[size_t(i)] * (std::max(s.lc[size_t(i)] - s.Cc.row(i).dot(xt), 0.0) - std::max(s.lc[size_t(i)], 0.0));
          for (long j = 0; j < nv; j++) {   // the multipliers of the trust-region sides of the box
            if (s.lb[j] <= -delta) slope += out_.zl[t * nv + j];
            if (s.ub[j] >= delta) slope += out_.zu[t * nv + j];
          }
        }
        pred = -m;
        std::copy_n(out_.x.data(), T * nv, dq.data());
      } else {
        std::fill_n(dq.data(), T * nv, 0.0), slope = 0.0;
      }
    }
    std::string note;
    if (out_.status != 0)
      note = "qp status " + std::to_string(out_.status) + " iters " + std::to_string(out_.iters) + " res stat "
             + std::to_string(out_.res_stat) + " ineq " + std::to_string(out_.res_ineq) + " comp "
             + std::to_string(out_.res_comp);
    return nb::make_tuple(dq, out_.status, out_.iters, pred, slope, note);
  }

  // Solver._trial: the step alpha dq from q, each root shifted clear of the ground -> (q_step, q_try, frames with a
  // missed ground pair, the terms of q_try or None when a frame missed a row). add_missed adds the missed rows.
  nb::tuple trial(roto::In<-1, -1> q, roto::In<-1, -1> dq, double alpha) {
    check(q);
    const long T = T_, nq = m_->nq, nv = nv_;
    roto::Out q_step = arr(q.data(), {size_t(T), size_t(nq)}), q_try = new_array({size_t(T), size_t(nq)});
    missed_.assign(size_t(T), {});
    long n_missed = 0;
    Terms tm;
    std::string error;
    {
      nb::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads_) reduction(+ : n_missed)
      for (long t = 0; t < T; t++) try {
          Ctx &c = ctx_[size_t(omp_get_thread_num())];
          double *qs = q_step.data() + t * nq, *qt = q_try.data() + t * nq;
          mj_integratePos(m_, qs, dq.data() + t * nv, alpha);
          std::copy_n(qs, nq, qt);
          restore_ground(c, qt);
          if (qt[0] == qs[0] && qt[1] == qs[1] && qt[2] == qs[2]) continue;
          // The missed pairs: the pairs of the step before its shift without a row in its stage
          std::copy_n(qs, nq, c.d->qpos);
          mj_kinematics(m_, c.d);
          ground_query(c.d, ground_margin_ + ground_near_, c.f, Vector3d::Zero());
          hull_.query(m_, c.d, ground_margin_, PoseDist(), c.f.hull);
          n_missed += missed_pairs(c.f, lin_[size_t(t)], missed_[size_t(t)].first, missed_[size_t(t)].second);
        } catch (const std::exception &e) {
#pragma omp critical
          error = std::string(e.what()) + " at frame " + std::to_string(t);
        }
      if (error.empty() && !n_missed) tm = run_pass(q_try.data(), false, 0.0, coll_margin_);
    }
    if (!error.empty()) throw std::runtime_error(error);
    if (n_missed) return nb::make_tuple(q_step, q_try, n_missed, nb::none());
    return nb::make_tuple(q_step, q_try, 0, to_dict(tm));
  }

  // The ground rows that the last trial missed join their stages, linearised at the iterate q -> rows added.
  long add_missed(roto::In<-1, -1> q) {
    check(q);
    long n = 0;
    for (long t = 0; t < T_; t++) {
      const auto &[sample, hull] = missed_[size_t(t)];
      if (sample.empty() && hull.empty()) continue;
      add_ground_rows(ctx_[0], int(t), lin_[size_t(t)], q.data() + t * m_->nq, sample, hull);
      n += long(sample.size() / 2 + hull.size());
    }
    return n;
  }

  // The collision rows of the trial poses q_step = q (+) step join the stages of the frames ->
  // rows added.
  long add_trial_rows(roto::Ints frames, roto::In<-1, -1> q_step, roto::In<-1, -1> step) {
    long n = 0;
    for (size_t i = 0; i < frames.shape(0); i++) {
      const long t = frames.data()[i];
      n += trial_rows(ctx_[0], int(t), q_step.data() + t * m_->nq, Map<const VectorXd>(step.data() + t * nv_, nv_),
                      false, w_coll_, cache_[size_t(t)], lin_[size_t(t)]);
    }
    return n;
  }

  // The stages of the second-order correction of the full step dq to q_full = q (+) dq,
  // before its root shift; frames also get the rows of trial_rows at the full step. step_qp(delta, true) solves them.
  void correct(roto::In<-1, -1> q_full, roto::In<-1, -1> dq, roto::Ints frames) {
    check(q_full);
    const long T = T_, nq = m_->nq, nv = nv_;
    std::vector<char> extra(size_t(T), 0);
    for (size_t i = 0; i < frames.shape(0); i++) extra[size_t(frames.data()[i])] = 1;
    nb::gil_scoped_release release;
    soc_ = lin_;
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads_)
    for (long t = 0; t < T; t++) {
      Ctx &c = ctx_[size_t(omp_get_thread_num())];
      Stage &s = soc_[size_t(t)];
      const double *qf = q_full.data() + t * nq;
      Map<const VectorXd> x(dq.data() + t * nv, nv);
      pose(c, int(t), qf, false);
      const VectorXd u = s.J6 * x;   // the moves of the bodies of the ground rows
      for (size_t i = 0; i < s.ls.size(); i++) {   // every row reads c(q_full) + C (dq' - dq) >= 0
        const int64_t sm = s.sample[2 * i], b = fs_bid_[size_t(sm)];
        const Vector3d p = Map<const Vector3d>(c.d->xpos + 3 * b)
                           + Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(c.d->xmat + 9 * b)
                             * fs_local_.row(sm).transpose();
        double dd, g[3];
        box_distance(p.data(), boxes_.row(s.sample[2 * i + 1]).data(), dd, g);
        s.ls[i] = s.Ws.row(long(i)).dot(u.segment<6>(6 * s.sb[i])) - (dd - ground_margin_);
      }
      if (!s.hull.empty()) {
        PoseDist rec;
        hull_.query_pairs(m_, c.d, s.hull, rec);
        for (size_t i = 0; i < s.hull.size(); i++)
          s.lh[i] = s.Wh.row(long(i)).dot(u.segment<6>(6 * s.hb[i])) - (rec.dist[s.hull[i]] - ground_margin_);
      }
      if (!s.pair.empty()) {
        PoseDist rec;
        coll_.query(m_, c.d, coll_margin_ + coll_near_, PoseDist(), rec);
        for (size_t i = 0; i < s.pair.size(); i++)
          s.lc[i] = s.Cc.row(long(i)).dot(x) - (rec.dist[s.pair[i]] - margin_[s.pair[i]]);
      }
      if (extra[size_t(t)]) trial_rows(c, int(t), qf, x, true, w_coll_, cache_[size_t(t)], s);
    }
  }

  // The stages of the last assemble, for Python: per frame a dict of the fields of ocp.Stage and solver.RowIds; soc:
  // those of the last second-order correction (correct).
  nb::list stages(bool soc) {
    nb::list out;
    const size_t n = size_t(nv_);
    auto rows = [&](const RowMat &C) { return arr(C.data(), {size_t(C.rows()), n}); };
    auto vecd = [&](const VectorXd &v) { return arr(v.data(), {size_t(v.size())}); };
    for (long t = 0; t < T_; t++) {
      const Stage &s = (soc ? soc_ : lin_)[size_t(t)];
      nb::dict d;
      const long ns = s.Ws.rows(), nh = s.Wh.rows();
      RowMat H = s.H.selfadjointView<Eigen::Lower>(), Cg(ns + nh + s.Cx.rows(), nv_);
      for (long i = 0; i < ns; i++) body_row(s, s.Ws, s.sb, i, Cg.row(i).data());
      for (long i = 0; i < nh; i++) body_row(s, s.Wh, s.hb, i, Cg.row(ns + i).data());
      if (s.Cx.rows()) Cg.bottomRows(s.Cx.rows()) = s.Cx;
      std::vector<double> lg = s.ls;
      lg.insert(lg.end(), s.lh.begin(), s.lh.end()), lg.insert(lg.end(), s.lx.begin(), s.lx.end());
      d["H"] = arr(H.data(), {n, n}), d["g"] = vecd(s.g), d["lb"] = vecd(s.lb), d["ub"] = vecd(s.ub);
      d["C_ground"] = rows(Cg), d["l_ground"] = to_array(lg, {lg.size()});
      d["C_coll"] = rows(s.Cc), d["l_coll"] = to_array(s.lc, {s.lc.size()}), d["w_coll"] = to_array(s.wc, {s.wc.size()});
      d["C_ten"] = rows(ten_A_), d["l_ten"] = vecd(s.lten);
      if (t + 1 < T_) d["vel_lo"] = vecd(s.vlo), d["vel_hi"] = vecd(s.vhi);
      if (s.cgrad.size())
        d["con_C"] = rows(s.conC), d["con_D"] = rows(s.conD), d["con_grad"] = vecd(s.cgrad), d["con_curv"] = vecd(s.ccurv);
      d["sample"] = to_array(s.sample, {s.sample.size() / 2, 2}), d["pair"] = to_array(s.pair, {s.pair.size()});
      d["hull"] = to_array(s.hull, {s.hull.size()}), d["covered"] = to_array(s.covered, {s.covered.size()});
      out.append(d);
    }
    return out;
  }

  // The second differences (T, nv) of the last assemble.
  roto::Out second_differences() { return arr(c_.data(), {size_t(T_), size_t(nv_)}); }

  // ------------------------------------------------------------------------------------------- the frame problem
  // FrameProblem.solve from q0 (nq) -> (q, steps, largest hard violation, collision violation). sides: (step, q1,
  // q2 or None) per fixed side; lo, hi: the joint ranges of the hinges.
  nb::tuple frame_solve(int t, bool collide, nb::list sides, double w_vel, roto::In<-1> q0, int max_iter,
                        roto::In<-1> lo, roto::In<-1> hi) {
    Ctx &c = ctx_[0];
    Prob P = prob(c, t, collide, w_vel, sides, lo.data(), hi.data());
    VectorXd q = Map<const VectorXd>(q0.data(), m_->nq);
    int it = 0;
    const Merit M = solve(c, P, q, max_iter, it);
    return nb::make_tuple(arr(q.data(), {size_t(q.size())}), it, M.hard_max, M.coll);
  }

  // FrameProblem.merit of q, with the proximal term if prox -> (cost, hard violation, its largest entry, collision
  // violation, ground violation).
  nb::tuple frame_merit(int t, bool collide, nb::list sides, double w_vel, roto::In<-1> q, bool prox,
                        roto::In<-1> lo, roto::In<-1> hi) {
    Ctx &c = ctx_[0];
    Prob P = prob(c, t, collide, w_vel, sides, lo.data(), hi.data());
    const Merit M = merit(c, P, q.data(), prox);
    return nb::make_tuple(M.cost, M.hard, M.hard_max, M.coll, M.ground);
  }

  // FrameProblem.start: the start pose of a frame of a pass.
  roto::Out frame_start(int t, nb::list sides, double w_vel, roto::In<-1> lo, roto::In<-1> hi) {
    Ctx &c = ctx_[0];
    Prob P = prob(c, t, true, w_vel, sides, lo.data(), hi.data());
    const VectorXd q = start(c, P);
    return arr(q.data(), {size_t(q.size())});
  }

  // warm.sequential_pass for every job (step, lo, hi, q (T, nq), steps (T), hard (T), coll (T), n_head[, follow,
  // mid]), at once: the frames after the first n_head (at least one) of each pass -> per job (q, steps, hard, coll).
  // A job with follow = k (warm.follow_job) takes the frames of the earlier job k, a pass in time order, before the
  // first one whose hinges mid leave the job's [lo, hi] (warm.shared_frames; at least the first frame holds them) as
  // soon as job k has solved that frame, and solves the frames after them, while job k runs on: per job it returns
  // (q, steps, hard, coll, the frames it took), and solves no frame when every frame of job k holds the hinges.
  nb::list sequential(nb::list jobs) {
    struct Job {
      int step, n_head;
      std::vector<double> lo, hi, q, hard, coll;
      VecI iters;
      int follow = -1;
      VecI mid;
      long shared = 0;
    };
    std::vector<Job> js;
    for (nb::handle h : jobs) {
      nb::tuple j = nb::cast<nb::tuple>(h);
      js.push_back({nb::cast<int>(j[0]), nb::cast<int>(j[7]), vec<double>(j[1]), vec<double>(j[2]), vec<double>(j[3]),
                    vec<double>(j[5]), vec<double>(j[6]), vec<int64_t>(j[4])});
      if (j.size() > 8) js.back().follow = nb::cast<int>(j[8]), js.back().mid = vec<int64_t>(j[9]);
    }
    const long T = T_, nq = m_->nq;
    const size_t n = js.size();
    for (size_t k = 0; k < n; k++) {
      const int f = js[k].follow;
      if (f >= 0 && (size_t(f) >= k || js[size_t(f)].step != 1 || js[size_t(f)].follow >= 0 || js[k].step != 1))
        throw nb::value_error("Engine.sequential: a job follows an earlier pass in time order");
    }
    while (wcache_.size() < n) wcache_.emplace_back(size_t(T_));
    // per job the frames in place, in the order of its pass: a follower reads those of its leader. A job ends at T,
    // also on an error, so no follower waits on it.
    std::unique_ptr<std::atomic<long>[]> done(new std::atomic<long>[n]);
    for (size_t k = 0; k < n; k++) done[k].store(std::max(js[k].n_head, 1));
    std::atomic<bool> failed{false};
    std::string error;
    {
      nb::gil_scoped_release release;
      // round robin over the threads: a leader runs before its follower or at the same time, on another thread
#pragma omp parallel for schedule(static, 1) num_threads(std::min(int(n), threads_))
      for (size_t k = 0; k < n; k++) {
        try {
          Job &j = js[k];
          long first = std::max(j.n_head, 1);
          if (j.follow >= 0) {
            const Job &L = js[size_t(j.follow)];
            auto holds = [&](long t) {
              for (int64_t h : j.mid) {
                const double v = L.q[size_t(t * nq + hinge_q_[size_t(h)])];
                if (v < j.lo[size_t(h)] || v > j.hi[size_t(h)]) return false;
              }
              return true;
            };
            long s = 0;
            for (;;) {
              const long ready = done[size_t(j.follow)].load(std::memory_order_acquire);
              while (s < ready && holds(s)) s++;
              if (s < ready || ready >= T || failed.load()) break;
              std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            if (s == 0 && !failed.load()) throw std::invalid_argument("Engine.sequential: the first frame leaves mid");
            j.shared = s;
            std::copy_n(L.q.data(), size_t(s * nq), j.q.data());
            std::copy_n(L.iters.data(), size_t(s), j.iters.data());
            std::copy_n(L.hard.data(), size_t(s), j.hard.data());
            std::copy_n(L.coll.data(), size_t(s), j.coll.data());
            first = failed.load() ? T : s;
          }
          Ctx &c = ctx_[size_t(omp_get_thread_num())];
          for (long i = first; i < T; i++) {
            const long t = j.step == 1 ? i : T - 1 - i;
            Prob P{int(t), w_coll_, k_.warm_vel, {}, j.lo.data(), j.hi.data(), &wcache_[k][size_t(t)]};
            P.sides.push_back(side(c, int(t), j.step, j.q.data() + (t - j.step) * nq,
                                   i > 1 ? j.q.data() + (t - 2 * j.step) * nq : nullptr));
            VectorXd q = start(c, P);
            int it = 0;
            const Merit M = solve(c, P, q, k_.warm_iter, it);
            std::copy_n(q.data(), nq, j.q.data() + t * nq);
            j.iters[size_t(t)] = it, j.hard[size_t(t)] = M.hard_max, j.coll[size_t(t)] = M.coll;
            done[k].store(i + 1, std::memory_order_release);
          }
        } catch (const std::exception &e) {
          failed.store(true);
#pragma omp critical
          error = e.what();
        }
        done[k].store(T, std::memory_order_release);
      }
    }
    if (!error.empty()) throw std::runtime_error(error);
    nb::list out;
    for (Job &j : js) {
      auto q = arr(j.q.data(), {size_t(T), size_t(nq)});
      auto iters = to_array(j.iters, {size_t(T)});
      auto hard = to_array(j.hard, {size_t(T)}), coll = to_array(j.coll, {size_t(T)});
      out.append(j.follow >= 0 ? nb::make_tuple(q, iters, hard, coll, j.shared) : nb::make_tuple(q, iters, hard, coll));
    }
    return out;
  }

  // The terms of warm.pick_passes of the passes cand (K, T, nq) -> (frame (T, K): FrameProblem.pick_merit without
  // sides; pair (T - 1, K, K): the contact cost of interval t between pass i at t and pass j at t + 1).
  nb::tuple pick_terms(roto::In<-1, -1, -1> cand, roto::In<-1> lo, roto::In<-1> hi) {
    const long K = long(cand.shape(0)), T = long(cand.shape(1)), nq = m_->nq;
    roto::Out frame = new_array({size_t(T), size_t(K)}),
              pair = new_array({size_t(std::max(T - 1, 0L)), size_t(K), size_t(K)});
    std::vector<Mat3> p(size_t(K * T));
    {
      nb::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads_)
      for (long t = 0; t < T; t++) {
        Ctx &c = ctx_[size_t(omp_get_thread_num())];
        for (long k = 0; k < K; k++) {
          c.scratch = {};
          Prob P{int(t), w_coll_, 0.0, {}, lo.data(), hi.data(), &c.scratch};
          const Merit M = merit(c, P, cand.data() + (k * T + t) * nq, false);
          frame.data()[t * K + k] = M.cost + k_.hard_w * M.hard * (M.hard_max > k_.hard_tol);
          p[size_t(k * T + t)] = c.f.p;
        }
      }
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads_)
      for (long t = 0; t < T - 1; t++)
        for (long i = 0; i < K; i++)
          for (long j = 0; j < K; j++)
            pair.data()[(t * K + i) * K + j] = contact(t, p[size_t(i * T + t)], p[size_t(j * T + t + 1)], nullptr,
                                                       nullptr);
    }
    return nb::make_tuple(frame, pair);
  }

  // Solver.clip_hinges of the hinge values qh.
  roto::Out clip(roto::In<-1> qh) {
    const size_t nh = hinge_q_.size();
    if (qh.shape(0) != nh) throw nb::value_error("clip: one value per hinge");
    VectorXd q = VectorXd::Zero(m_->nq);
    for (size_t h = 0; h < nh; h++) q[hinge_q_[h]] = qh.data()[h];
    clip_hinges(ctx_[0], q.data(), hinge_lo_.data(), hinge_hi_.data());
    roto::Out out = new_array({nh});
    for (size_t h = 0; h < nh; h++) out.data()[h] = q[hinge_q_[h]];
    return out;
  }

  // Solver.restore_ground of the poses q (F, nq), on every core.
  roto::Out restore(roto::In<-1, -1> q) {
    const long F = long(q.shape(0)), nq = m_->nq;
    roto::Out out = arr(q.data(), {size_t(F), size_t(nq)});
    std::string error;
    {
      nb::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads_)
      for (long t = 0; t < F; t++) try {
          restore_ground(ctx_[size_t(omp_get_thread_num())], out.data() + t * nq);
        } catch (const std::exception &e) {
#pragma omp critical
          error = std::string(e.what()) + " at frame " + std::to_string(t);
        }
    }
    if (!error.empty()) throw std::runtime_error(error);
    return out;
  }

  // Seconds since the last call, summed over the threads: kinematics, tracking costs, mesh and gap costs, ground
  // queries, collision queries, body Jacobians, Hessians; frame QPs; the step QPs, and of them the reduced systems,
  // their factors and their solves.
  nb::list seconds() {
    nb::list out;
    for (int k = 0; k < 8; k++) {
      double sum = 0.0;
      for (Ctx &c : ctx_) sum += c.sec[k], c.sec[k] = 0.0;
      out.append(sum);
    }
    out.append(sec_qp_), sec_qp_ = 0.0;
    for (double &x : qp_.sec) out.append(x), x = 0.0;
    return out;
  }

  // (frame QPs solved, failed, their iterations) since the last call.
  nb::tuple qp_counts() {
    long n = 0, fail = 0, iters = 0;
    for (Ctx &c : ctx_) n += c.n_qp, fail += c.n_fail, iters += c.qp_iters, c.n_qp = c.n_fail = c.qp_iters = 0;
    return nb::make_tuple(n, fail, iters);
  }

 private:
  // One frame of a step QP before its trust region. A ground row of a (sample, box) pair or of a hull pair moves one
  // body: row i = W_i J6_b, with J6 (6 B, nv) the Jacobians (translation, then rotation) of the bodies `bodies` at
  // the linearisation, Ws and sb for the sample pairs, Wh and hb for the hull pairs. Cx: the ground rows of trial
  // poses; Cc: the collision rows; ten: the tendon rows (lten their bounds), or null.
  struct Stage {
    MatrixXd H;
    VectorXd g, lb, ub, lten;
    RowMat J6, Ws, Wh, Cx, Cc;
    VecI bodies;
    std::vector<int> sb, hb;
    std::vector<double> ls, lh, lx, lc, wc;
    VecI sample, hull, covered, pair;   // (sample, box) per row of Ws; the hull pair per row of Wh; the keys
                                        // sample * boxes + box with a row, ascending; the pair per row of Cc
    const RowMat *ten = nullptr;
    RowMat conC, conD;                  // of the trajectory QP: the contact rows of the interval to the next frame
    VectorXd cgrad, ccurv, vlo, vhi;    // and its velocity bounds
  };
  // Fixed frames on one side of frame t (warm.Side): q1 the neighbour s = t - step, v2 = q1 (-) q_{s - step}; i: the
  // contact interval i -> i + 1 between s and t; p1: the slot positions of q1.
  struct Side {
    int step = 1;
    long i = 0;
    bool has2 = false;
    VectorXd q1, v2;
    Mat3 p1;
  };
  struct Prob {   // warm.FrameProblem
    int t;
    double w_coll, w_vel;
    std::vector<Side> sides;
    const double *lo, *hi;
    std::array<Kept, 2> *kept;
  };
  struct Merit {
    double cost = 0, hard = 0, hard_max = 0, coll = 0, ground = 0;
  };

  // The position in st.bodies of body b, whose Jacobians of the frame f join st.J6 when it is new.
  int body_slot(Stage &st, const Frame &f, int64_t b) const {
    const auto at = std::find(st.bodies.begin(), st.bodies.end(), b);
    if (at != st.bodies.end()) return int(at - st.bodies.begin());
    const long k = long(st.bodies.size());
    st.bodies.push_back(b);
    st.J6.conservativeResize(6 * k + 6, nv_);
    st.J6.middleRows(6 * k, 3) = Map<const RowMat>(f.jacp.data() + b * 3 * nv_, 3, nv_);
    st.J6.middleRows(6 * k + 3, 3) = Map<const RowMat>(f.jacr.data() + b * 3 * nv_, 3, nv_);
    return int(k);
  }

  // The row scale (u' Jp + (r x u)' Jr) of body b joins (W, wb, l) with the bound lo.
  void push_body_row(Stage &st, const Frame &f, int64_t b, const Vector3d &r, const Vector3d &u, double scale,
                     double lo, RowMat &W, std::vector<int> &wb, std::vector<double> &l) const {
    W.conservativeResize(W.rows() + 1, 6);
    W.row(W.rows() - 1) << scale * u.transpose(), scale * r.cross(u).transpose();
    wb.push_back(body_slot(st, f, b)), l.push_back(lo);
  }

  // The ground row of the hull pair i of the query rec at the pose of d joins st: -u' J of its robot body at its
  // witness point (the box does not move).
  void push_hull_row(Ctx &c, Stage &st, const PoseDist &rec, int64_t i) const {
    Vector3d u = rec.p2.row(i) - rec.p1.row(i);
    const double norm = u.norm();
    const bool flat = !(rec.dist[i] < rec.cutoff) || norm < 1e-12;
    if (!flat) u /= rec.dist[i] < 0 ? -norm : norm;
    const int64_t b = hull_.body[size_t(2 * i)];
    push_body_row(st, c.f, b, rec.p1.row(i).transpose() - Map<const Vector3d>(c.d->xpos + 3 * b), u, flat ? 0.0 : -1.0,
                  ground_margin_ - rec.dist[i], st.Wh, st.hb, st.lh);
    st.hull.push_back(i);
  }

  // Row i of the rows (W, wb) of st into out (nv).
  void body_row(const Stage &st, const RowMat &W, const std::vector<int> &wb, long i, double *out) const {
    Map<Eigen::RowVectorXd>(out, nv_).noalias() = W.row(i) * st.J6.middleRows(6 * wb[size_t(i)], 6);
  }

  static void push_row(RowMat &C, std::vector<double> &l, const double *row, double lo, long nv) {
    C.conservativeResize(C.rows() + 1, nv);
    std::copy_n(row, nv, C.row(C.rows() - 1).data());
    l.push_back(lo);
  }

  Side side(Ctx &c, int t, int step, const double *q1, const double *q2) const {
    Side s;
    s.step = step, s.i = (step == 1 ? t : t + 1) - 1;
    s.q1 = Map<const VectorXd>(q1, m_->nq);
    if (q2) {
      s.has2 = true, s.v2.resize(nv_);
      mj_differentiatePos(m_, s.v2.data(), 1.0, q2, q1);
    }
    if (con_w_[size_t(s.i)].size()) {
      std::copy_n(q1, m_->nq, c.d->qpos);
      mj_kinematics(m_, c.d);
      slots(c.d, s.p1, c.f.r, c.f.n);
    }
    return s;
  }

  Prob prob(Ctx &c, int t, bool collide, double w_vel, nb::list sides, const double *lo, const double *hi) {
    while (wcache_.empty()) wcache_.emplace_back(size_t(T_));
    Prob P{t, collide ? w_coll_ : 0.0, w_vel, {}, lo, hi, &wcache_[0][size_t(t)]};
    for (nb::handle h : sides) {
      nb::tuple s = nb::cast<nb::tuple>(h);
      const std::vector<double> q1 = vec<double>(s[1]), q2 = s[2].is_none() ? std::vector<double>() : vec<double>(s[2]);
      P.sides.push_back(side(c, t, nb::cast<int>(s[0]), q1.data(), q2.empty() ? nullptr : q2.data()));
    }
    return P;
  }

  // The contact rows of interval i at the slot positions p of frame i and pn of frame i + 1 -> their Huber cost; hg,
  // hc (rows): their gradients and curvatures, or null.
  double contact(long i, const Mat3 &p, const Mat3 &pn, double *hg, double *hc) const {
    const VecI &ks = con_slots_[size_t(i)];
    double cost = 0.0, g, cu;
    for (size_t k = 0; k < ks.size(); k++)
      for (int e = 0; e < 2; e++) {
        const long row = 2 * long(k) + e;
        const double r = con_disp_[size_t(i)][row] - (con_tan_next_[size_t(i)].row(row).dot(pn.row(ks[k]))
                                                      - con_tan_[size_t(i)].row(row).dot(p.row(ks[k])));
        cost += huber(r, con_w_[size_t(i)][row], con_delta_, g, cu);
        if (hg) hg[row] = g, hc[row] = cu;
      }
    return cost;
  }

  // FrameProblem.merit of pose q; c.f holds its frame.
  Merit merit(Ctx &c, const Prob &P, const double *q, bool prox) {
    eval(c, P.t, q, false, coll_margin_, *P.kept);
    const Frame &f = c.f;
    Merit M;
    double cost = f.point + f.normal + f.mesh + f.gap;
    auto hard = [&](double e) {
      if (e > 0.0) M.hard += e, M.hard_max = std::max(M.hard_max, e);
    };
    VectorXd &v = c.v, &sum = c.vsum;
    v.resize(nv_), sum.setZero(nv_);
    const size_t nh = hinge_q_.size();
    for (const Side &s : P.sides) {
      mj_differentiatePos(m_, v.data(), 1.0, s.q1.data(), q);
      if (prox && P.w_vel > 0.0) {
        double a = 0.0;
        for (int64_t j : hinge_d_) a += v[j] * v[j];
        cost += 0.5 * P.w_vel * a;
      }
      if (s.has2) cost += 0.5 * lam_.dot((v - s.v2).cwiseAbs2());
      if (con_w_[size_t(s.i)].size()) cost += s.step == 1 ? contact(s.i, s.p1, f.p, nullptr, nullptr)
                                                          : contact(s.i, f.p, s.p1, nullptr, nullptr);
      sum += v;
      for (size_t h = 0; h < nh; h++) hard(std::fabs(q[hinge_q_[h]] - s.q1[hinge_q_[h]]) - vmax_[long(h)]);
    }
    if (P.sides.size() == 2) cost += 0.5 * lam_.dot(sum.cwiseAbs2());
    for (long i = 0; i < f.h.size(); i++) M.ground += std::max(ground_margin_ - f.h[i], 0.0), hard(ground_margin_ - f.h[i]);
    for (long i = 0; i < f.hull.dist.size(); i++)
      M.ground += std::max(ground_margin_ - f.hull.dist[i], 0.0), hard(ground_margin_ - f.hull.dist[i]);
    for (size_t h = 0; h < nh; h++) hard(std::max(P.lo[h] - q[hinge_q_[h]], q[hinge_q_[h]] - P.hi[h]));
    for (long r = 0; r < ten_b_.size(); r++) {
      double a = ten_b_[r];
      for (size_t h = 0; h < nh; h++) a -= ten_Ah_(r, long(h)) * q[hinge_q_[h]];
      hard(a);
    }
    M.coll = (margin_ - f.coll.dist).cwiseMax(0.0).sum();
    M.cost = cost + P.w_coll * M.coll;
    return M;
  }

  // ocp.box: [-delta, delta] intersected with [lb, ub].
  static void box(const VectorXd &lb, const VectorXd &ub, double delta, VectorXd &lx, VectorXd &ux) {
    lx.resize(lb.size()), ux.resize(lb.size());
    for (long j = 0; j < lb.size(); j++) {
      double lo = std::max(lb[j], -delta), hi = std::min(ub[j], delta);
      const bool bad = lo > hi;
      if (bad && lb[j] > 0.0) hi = lo;
      if (bad && ub[j] < 0.0) lo = hi;
      lx[j] = lo, ux[j] = hi;
    }
  }

  // The QP stage of st at the trust region delta: its box and its hard rows within reach of the box (ocp.reachable).
  void to_qp(const Stage &st, double delta, roto::QpStage &o) const {
    const long n = st.g.size(), nx = st.Cx.rows(), nt = st.ten ? st.ten->rows() : 0, ns = st.Ws.rows(), nh = st.Wh.rows();
    o.H = st.H, o.g = st.g;
    box(st.lb, st.ub, delta, o.lx, o.ux);
    o.hard.resize(nx + nt, n), o.lhard.resize(nx + nt);
    if (nx) o.hard.topRows(nx) = st.Cx, o.lhard.head(nx) = Map<const VectorXd>(st.lx.data(), nx);
    if (nt) o.hard.bottomRows(nt) = *st.ten, o.lhard.tail(nt) = st.lten;
    o.J6 = st.J6;
    o.fW.resize(ns + nh, 6), o.lfact.resize(ns + nh), o.fb = st.sb;
    o.fb.insert(o.fb.end(), st.hb.begin(), st.hb.end());
    if (ns) o.fW.topRows(ns) = st.Ws, o.lfact.head(ns) = Map<const VectorXd>(st.ls.data(), ns);
    if (nh) o.fW.bottomRows(nh) = st.Wh, o.lfact.tail(nh) = Map<const VectorXd>(st.lh.data(), nh);
    auto reach = [&](const auto &row, double &lo) {
      double rmax = 0.0, rmin = 0.0;
      for (long j = 0; j < n; j++) {
        const double a = row[j] * o.lx[j], b = row[j] * o.ux[j];
        rmax += std::max(a, b), rmin += std::min(a, b);
      }
      if (lo > rmax) lo = rmax - k_.row_inset * (rmax - rmin);
    };
    for (long i = 0; i < nx + nt; i++) reach(o.hard.row(i), o.lhard[i]);
    Eigen::RowVectorXd row(n);
    for (long i = 0; i < ns + nh; i++) {
      row.noalias() = o.fW.row(i) * o.J6.middleRows(6 * o.fb[size_t(i)], 6);
      reach(row, o.lfact[i]);
    }
    o.soft = st.Cc;
    o.lsoft = Map<const VectorXd>(st.lc.data(), long(st.lc.size()));
    o.wsoft = Map<const VectorXd>(st.wc.data(), long(st.wc.size()));
  }

  // ocp.solve_frame_qp -> status; dq and lam, the largest multiplier of a hard row or of a box side that bounds the
  // frame problem.
  int frame_qp(Ctx &c, const Stage &st, double delta, VectorXd &dq, double &lam) {
    const double t0 = omp_get_wtime();
    c.qs.resize(1);
    to_qp(st, delta, c.qs[0]);
    c.qp.solve(c.qs, nullptr, nullptr, VecI(), roto::QpArgs(), c.out);
    c.sec[7] += omp_get_wtime() - t0;
    c.n_qp++, c.qp_iters += c.out.iters, c.n_fail += c.out.status != 0;
    lam = 0.0;
    if (c.out.status != 0) return c.out.status;
    dq = c.out.x;
    for (long j = 0; j < dq.size(); j++) {
      const double net = c.out.zl[j] - c.out.zu[j];
      if (st.lb[j] > -delta) lam = std::max(lam, net);
      if (st.ub[j] < delta) lam = std::max(lam, -net);
    }
    if (c.out.zhard.size()) lam = std::max(lam, c.out.zhard.maxCoeff());
    return 0;
  }

  void slot_row(const Frame &f, long k, const Vector3d &u, double *out) const {
    const int64_t b = slot_bid_[size_t(k)];
    point_row(f.jacp.data() + b * 3 * nv_, f.jacr.data() + b * 3 * nv_, nv_, f.r.row(k).transpose(), u, out);
  }

  // The ground rows of the linearised frame c.f over the step box [lx, ux] into st.
  void ground_rows(Ctx &c, const double *lx, const double *ux, Stage &st) const {
    const Frame &f = c.f;
    const VecI keep = undominated(c, f, lx, ux);
    long row = st.Ws.rows();
    st.Ws.conservativeResize(row + long(keep.size()), 6);   // once: a row at a time copies the rows before it
    for (int64_t i : keep) {
      const int64_t s = f.gs[size_t(i)], b = fs_bid_[size_t(s)];
      const Vector3d r = Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(c.d->xmat + 9 * b)
                         * fs_local_.row(s).transpose();
      const Vector3d u = Map<const Vector3d>(f.gg.data() + 3 * i);
      st.Ws.row(row++) << u.transpose(), r.cross(u).transpose();
      st.sb.push_back(body_slot(st, f, b)), st.ls.push_back(ground_margin_ - f.gd[size_t(i)]);
      st.sample.push_back(s), st.sample.push_back(f.gp[size_t(i)]);
    }
    for (int64_t i : hull_near(f)) push_hull_row(c, st, f.hull, i);
    st.covered.resize(f.gs.size());
    for (size_t i = 0; i < f.gs.size(); i++) st.covered[i] = f.gs[i] * boxes_.rows() + f.gp[i];
  }

  // FrameProblem.stage: the linearised frame problem at q.
  void stage(Ctx &c, const Prob &P, const double *q, double delta, Stage &st) {
    eval(c, P.t, q, true, distmax_, *P.kept);
    const Frame &f = c.f;
    const long nv = nv_;
    const size_t nh = hinge_q_.size();
    st = Stage();
    st.H = f.H, st.g = f.g;
    st.lb.setConstant(nv, -INFINITY), st.ub.setConstant(nv, INFINITY);
    for (size_t h = 0; h < nh; h++)
      st.lb[hinge_d_[h]] = P.lo[h] - q[hinge_q_[h]], st.ub[hinge_d_[h]] = P.hi[h] - q[hinge_q_[h]];
    VectorXd &v = c.v, &sum = c.vsum, e(nv);
    v.resize(nv), sum.setZero(nv);
    Eigen::Matrix<double, 3, 3, Eigen::RowMajor> D, Dsum = Eigen::Matrix3d::Zero();
    auto add = [&](const VectorXd &x, const Eigen::Matrix<double, 3, 3, Eigen::RowMajor> &J, double scale) {
      const Vector3d rot = J.transpose() * x.segment<3>(3);   // J' x: J the identity but on the root rotation
      st.g += scale * x;
      st.g.segment<3>(3) += rot - scale * x.segment<3>(3);
    };
    for (const Side &s : P.sides) {
      mj_differentiatePos(m_, v.data(), 1.0, s.q1.data(), q);
      mjd_subQuat(q + 3, s.q1.data() + 3, D.data(), nullptr);
      for (int64_t j : hinge_d_) st.H(j, j) += P.w_vel, st.g[j] += P.w_vel * v[j];
      if (s.has2) {
        st.H.diagonal() += lam_;
        e = lam_.cwiseProduct(v - s.v2);
        add(e, D, 1.0);
      }
      if (const long rows = con_w_[size_t(s.i)].size()) {
        VectorXd hg(rows), hc(rows);
        const bool later = s.step == 1;
        later ? contact(s.i, s.p1, f.p, hg.data(), hc.data()) : contact(s.i, f.p, s.p1, hg.data(), hc.data());
        const RowMat &dirs = later ? con_tan_next_[size_t(s.i)] : con_tan_[size_t(s.i)];
        RowMat A(rows, nv);
        for (long r = 0; r < rows; r++)
          slot_row(f, con_slots_[size_t(s.i)][size_t(r / 2)], dirs.row(r).transpose(), A.row(r).data());
        st.H.noalias() += A.transpose() * (hc.asDiagonal() * A);
        st.g.noalias() -= double(s.step) * (A.transpose() * hg);
      }
      sum += v, Dsum += D;
      for (size_t h = 0; h < nh; h++) {   // q1 holds the joint ranges, so the box holds q1 - q
        const double d1 = s.q1[hinge_q_[h]] - q[hinge_q_[h]];
        st.lb[hinge_d_[h]] = std::max(st.lb[hinge_d_[h]], d1 - vmax_[long(h)]);
        st.ub[hinge_d_[h]] = std::min(st.ub[hinge_d_[h]], d1 + vmax_[long(h)]);
      }
    }
    if (P.sides.size() == 2) {   // the second difference centred at t
      st.H.diagonal() += 4.0 * lam_;
      e = lam_.cwiseProduct(sum);
      add(e, Dsum, 2.0);
    }
    VectorXd lx, ux;
    box(st.lb, st.ub, delta, lx, ux);
    ground_rows(c, lx.data(), ux.data(), st);
    for (long i = 0; P.w_coll > 0.0 && i < margin_.size(); i++)   // every pair the distance query resolves
      if (f.coll.dist[i] < distmax_) {
        coll_.gradient(c.d, f.jacp.data(), f.jacr.data(), nv, f.coll, i, c.tmp.data(), c.tmp.data() + nv);
        push_row(st.Cc, st.lc, c.tmp.data(), margin_[i] - f.coll.dist[i], nv);
        st.wc.push_back(P.w_coll);
      }
    st.ten = &ten_A_;
    st.lten = ten_b_;
    for (long r = 0; r < ten_b_.size(); r++)
      for (size_t h = 0; h < nh; h++) st.lten[r] -= ten_Ah_(r, long(h)) * q[hinge_q_[h]];
  }

  // The pairs of the frame f under the margin without a row in the stage st -> whether any; sample (n, 2) and hull.
  bool missed_pairs(const Frame &f, const Stage &st, VecI &sample, VecI &hull) const {
    const double low = ground_margin_ - k_.hard_tol;
    sample.clear(), hull.clear();
    for (size_t i = 0; i < f.gs.size(); i++)
      if (f.gd[i] < low && !std::binary_search(st.covered.begin(), st.covered.end(), f.gs[i] * boxes_.rows() + f.gp[i]))
        sample.push_back(f.gs[i]), sample.push_back(f.gp[i]);
    for (long i = 0; i < f.hull.dist.size(); i++)
      if (f.hull.dist[i] < low && std::find(st.hull.begin(), st.hull.end(), i) == st.hull.end()) hull.push_back(i);
    return !sample.empty() || !hull.empty();
  }

  void pose(Ctx &c, int t, const double *q, bool with_jac) const {
    mjData *d = c.d;
    for (size_t i = 0; i < mocap_.size(); i++) {
      std::copy_n(obj_pos_.row(long(i) * T_ + t).data(), 3, d->mocap_pos + 3 * mocap_[i]);
      std::copy_n(obj_quat_.row(long(i) * T_ + t).data(), 4, d->mocap_quat + 4 * mocap_[i]);
    }
    std::copy_n(q, m_->nq, d->qpos);
    mj_kinematics(m_, d);
    mj_comPos(m_, d);
    if (!with_jac) return;
    const long n = m_->nbody * 3 * nv_;
    c.f.jacp.assign(size_t(n), 0.0), c.f.jacr.assign(size_t(n), 0.0);
    for (int b = 1; b < m_->nbody; b++)
      mj_jacBody(m_, d, c.f.jacp.data() + b * 3 * nv_, c.f.jacr.data() + b * 3 * nv_, b);
  }

  // The rows of the (sample, box) pairs sample and of the hull pairs hull, linearised at the
  // iterate q of the stage st of frame t, join it.
  void add_ground_rows(Ctx &c, int t, Stage &st, const double *q, const VecI &sample, const VecI &hull) const {
    pose(c, t, q, true);
    const Frame &f = c.f;
    for (size_t i = 0; i < sample.size(); i += 2) {
      const int64_t s = sample[i], p = sample[i + 1], b = fs_bid_[size_t(s)];
      const Vector3d r = Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(c.d->xmat + 9 * b)
                         * fs_local_.row(s).transpose(),
                     x = Map<const Vector3d>(c.d->xpos + 3 * b) + r;
      double dd, g[3];
      box_distance(x.data(), boxes_.row(p).data(), dd, g);
      push_body_row(st, f, b, r, Map<const Vector3d>(g), 1.0, ground_margin_ - dd, st.Ws, st.sb, st.ls);
      st.sample.push_back(s), st.sample.push_back(p);
      const int64_t key = s * boxes_.rows() + p;
      const auto at = std::lower_bound(st.covered.begin(), st.covered.end(), key);
      if (at == st.covered.end() || *at != key) st.covered.insert(at, key);
    }
    if (hull.empty()) return;
    PoseDist rec;
    hull_.query_pairs(m_, c.d, hull, rec);
    for (int64_t i : hull) push_hull_row(c, st, rec, i);
  }

  // The rows of the rejected trial pose q_trial = q (+) step of frame t: its ground rows (ground) and its
  // collision rows (coll) join st -> rows added.
  int trial_rows(Ctx &c, int t, const double *q_trial, const VectorXd &step, bool ground, double w_coll,
                 std::array<Kept, 2> &kept, Stage &st) {
    eval(c, t, q_trial, true, coll_margin_, kept);
    const Frame &f = c.f;
    const long nv = nv_;
    Map<const VectorXd> row(c.tmp.data(), nv);
    int n = 0;
    for (size_t i = 0; ground && i < f.gs.size(); i++) {
      if (!(f.gd[i] < ground_margin_)) continue;
      const int64_t s = f.gs[i], b = fs_bid_[size_t(s)];
      const Vector3d r = Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(c.d->xmat + 9 * b)
                         * fs_local_.row(s).transpose();
      point_row(f.jacp.data() + b * 3 * nv, f.jacr.data() + b * 3 * nv, nv, r, Map<const Vector3d>(f.gg.data() + 3 * i),
                c.tmp.data());
      push_row(st.Cx, st.lx, c.tmp.data(), ground_margin_ - f.gd[i] + row.dot(step), nv), n++;
    }
    for (long i = 0; ground && i < f.hull.dist.size(); i++) {
      if (!(f.hull.dist[i] < ground_margin_)) continue;
      hull_.gradient(c.d, f.jacp.data(), f.jacr.data(), nv, f.hull, i, c.tmp.data(), c.tmp.data() + nv);
      push_row(st.Cx, st.lx, c.tmp.data(), ground_margin_ - f.hull.dist[i] + row.dot(step), nv), n++;
    }
    for (long i = 0; w_coll > 0.0 && i < margin_.size(); i++) {
      if (!(f.coll.dist[i] < margin_[i])) continue;
      coll_.gradient(c.d, f.jacp.data(), f.jacr.data(), nv, f.coll, i, c.tmp.data(), c.tmp.data() + nv);
      push_row(st.Cc, st.lc, c.tmp.data(), margin_[i] - f.coll.dist[i] + row.dot(step), nv), n++;
      st.wc.push_back(w_coll), st.pair.push_back(i);
    }
    return n;
  }

  // FrameProblem.solve: Gauss-Newton steps from q (in place) -> the merit terms of the result; it: the steps.
  Merit solve(Ctx &c, const Prob &P, VectorXd &q, int max_iter, int &it) {
    const long nq = m_->nq;
    Merit M = merit(c, P, q.data(), true), Mt;
    double rho = 0.0, delta = k_.delta_max, lam = 0.0, alpha = 0.0, merit0 = 0.0;
    bool have = false;
    Stage st;
    VectorXd dq, q_try(nq);
    VecI sample, hull;
    for (it = 0; it < max_iter;) {
      if (!have) stage(c, P, q.data(), delta, st), have = true;
      const int status = frame_qp(c, st, delta, dq, lam);
      bool accepted = false, missed = false;
      if (status == 0) {
        rho = std::max(lam, 0.5 * (rho + lam));   // Powell's
        merit0 = M.cost + rho * M.hard;
        for (double a : k_.alphas) {
          alpha = a, q_try = q;
          mj_integratePos(m_, q_try.data(), dq.data(), alpha);
          Mt = merit(c, P, q_try.data(), true);
          if ((missed = missed_pairs(c.f, st, sample, hull))) break;
          if ((accepted = Mt.cost + rho * Mt.hard < merit0)) break;
        }
      }
      if (missed) {
        add_ground_rows(c, P.t, st, q.data(), sample, hull);
        continue;
      }
      it++;
      if (!accepted) {
        delta *= 0.5;
        if (delta < k_.delta_min) break;
        int rows = 0;
        if (status == 0 && ((P.w_coll > 0.0 && Mt.coll > M.coll + k_.raise_tol) || Mt.ground > M.ground + k_.raise_tol))
          rows = trial_rows(c, P.t, q_try.data(), alpha * dq, true, P.w_coll, *P.kept, st);
        if (!rows && status == 0 && dq.cwiseAbs().maxCoeff() < k_.step_tol && M.hard_max <= k_.hard_tol) break;
        continue;
      }
      q = q_try, M = Mt, have = false;
      const double rel = (merit0 - (M.cost + rho * M.hard)) / std::max(std::fabs(merit0), 1e-12);
      delta = alpha >= 1.0 ? std::min(2.0 * delta, k_.delta_max) : std::max(0.5 * delta, k_.delta_min);
      if ((rel < k_.ftol || alpha * dq.cwiseAbs().maxCoeff() < k_.step_tol) && M.hard_max <= k_.hard_tol) break;
    }
    return M;
  }

  // Solver.clip_hinges of the hinges of q, in place, for the joint ranges lo, hi.
  void clip_hinges(Ctx &c, double *q, const double *lo, const double *hi) {
    const long nh = long(hinge_q_.size());
    VectorXd qh(nh), qc(nh);
    for (long h = 0; h < nh; h++) qh[h] = q[hinge_q_[size_t(h)]], qc[h] = std::min(std::max(qh[h], lo[h]), hi[h]);
    auto violation = [&](const VectorXd &x) { return ten_b_.size() ? (ten_b_ - ten_Ah_ * x).maxCoeff() : 0.0; };
    if (violation(qc) > 0.0) {
      Stage st;
      st.H = MatrixXd::Identity(nh, nh), st.g = qc - qh;
      st.lb = Map<const VectorXd>(lo, nh) - qc, st.ub = Map<const VectorXd>(hi, nh) - qc;
      st.ten = &ten_Ah_, st.lten = ten_b_ - ten_Ah_ * qc;
      VectorXd dx;
      double lam;
      if (frame_qp(c, st, k_.clip_reach, dx, lam) != 0 || violation(qc + dx) > k_.hard_tol)
        throw std::runtime_error("no hinge values inside the joint and tendon ranges");
      qc += dx;
    }
    for (long h = 0; h < nh; h++) q[hinge_q_[size_t(h)]] = qc[h];
  }

  // FrameProblem.start: the start pose of a frame of a pass.
  VectorXd start(Ctx &c, const Prob &P) {
    const Side &s = P.sides[0];
    if (!s.has2) return s.q1;
    VectorXd q = s.q1;
    mj_integratePos(m_, q.data(), s.v2.data(), 1.0);
    clip_hinges(c, q.data(), P.lo, P.hi);
    restore_ground(c, q.data());
    auto pick = [&](const VectorXd &x) {
      const Merit M = merit(c, P, x.data(), false);
      return M.cost + k_.hard_w * M.hard * (M.hard_max > k_.hard_tol);
    };
    return pick(s.q1) <= pick(q) ? s.q1 : q;
  }

  // ------------------------------------------------------------------------------------------- out of the ground
  struct Rows {   // rows G d >= b of a root translation d, and their lift rows d_z >= lift
    std::vector<double> G, b, lift;
  };

  // The rows of the root shift at the pose of c.d translated by shift -> whether every pair clears.
  bool shift_rows(Ctx &c, const Vector3d &shift, Rows &R) const {
    mjData *d = c.d;
    Frame &f = c.f;
    const double margin = ground_margin_, reach = margin + ground_near_;
    R.G.clear(), R.b.clear(), R.lift.clear();
    ground_query(d, reach, f, shift);
    std::vector<double> x0(robot_geom_.size() * 3);
    for (size_t i = 0; i < robot_geom_.size(); i++) {
      double *x = d->geom_xpos + 3 * robot_geom_[i];
      std::copy_n(x, 3, x0.data() + 3 * i);
      for (int a = 0; a < 3; a++) x[a] += shift[a];
    }
    hull_.query(m_, d, reach, PoseDist(), f.hull);
    double hmin = INFINITY;
    for (double h : f.gd) hmin = std::min(hmin, h);
    for (long i = 0; i < f.hull.dist.size(); i++)
      if (f.hull.dist[i] < reach) hmin = std::min(hmin, f.hull.dist[i]);
    const bool clear = hmin >= margin - k_.hard_tol;
    auto row = [&](const Vector3d &g, double h, double z, int64_t box) {
      R.G.insert(R.G.end(), g.data(), g.data() + 3);
      R.b.push_back(margin - h + g.dot(shift));
      R.lift.push_back(boxes_(box, 5) + margin - z + shift[2]);
    };
    if (!clear || !shift.isZero(0.0)) {
      for (size_t i = 0; i < f.gs.size(); i++) {
        const int64_t s = f.gs[i], b = fs_bid_[size_t(s)];
        const double z = d->xpos[3 * b + 2] + shift[2]
                         + Map<const Row3>(d->xmat + 9 * b + 6).dot(fs_local_.row(s));
        row(Map<const Vector3d>(f.gg.data() + 3 * i), f.gd[i], z, f.gp[i]);
      }
      for (long i = 0; i < f.hull.dist.size(); i++) {
        if (!(f.hull.dist[i] < reach)) continue;
        Vector3d u = f.hull.p2.row(i) - f.hull.p1.row(i);   // the robot is the first body of the pair
        const double norm = u.norm();
        u = norm < 1e-12 ? Vector3d::Zero().eval() : (-u / (f.hull.dist[i] < 0 ? -norm : norm)).eval();
        double z = INFINITY;
        for (int64_t k = hull_.start[size_t(i)]; k < hull_.start[size_t(i)] + hull_.count[size_t(i)]; k++) {
          const int64_t g = hull_.a[size_t(k)];
          const double *Rz = d->geom_xmat + 9 * g + 6, *bb = m_->geom_aabb + 6 * g;
          double low = d->geom_xpos[3 * g + 2];
          for (int a = 0; a < 3; a++) low += Rz[a] * bb[a] - std::fabs(Rz[a]) * bb[3 + a];
          z = std::min(z, low);
        }
        row(u, f.hull.dist[i], z, hull_box_[size_t(i)]);
      }
    }
    for (size_t i = 0; i < robot_geom_.size(); i++) std::copy_n(x0.data() + 3 * i, 3, d->geom_xpos + 3 * robot_geom_[i]);
    return clear;
  }

  // The least-norm d with G d >= b; rows that no d holds together give way to their lift
  // rows, the one of least lift first, in place.
  static Vector3d least_translation(Rows &R) {
    Vector3d x;
    for (;;) {
      const std::vector<int64_t> conflict = roto::least_norm(R.G.data(), R.b.data(), R.b.size(), x.data());
      if (conflict.empty()) return x;
      size_t i = size_t(conflict[0]);
      for (int64_t k : conflict)
        if (R.lift[size_t(k)] < R.lift[i]) i = size_t(k);
      R.G[3 * i] = 0.0, R.G[3 * i + 1] = 0.0, R.G[3 * i + 2] = 1.0;
      R.b[i] = R.lift[i], R.lift[i] = INFINITY;
    }
  }

  // One descent of the root shift -> whether a shift clears; best: the shift.
  bool descend(Ctx &c, Rows R, Vector3d &best) const {
    Vector3d d = least_translation(R);
    bool found = false;
    Rows add;
    for (int round = 0; round < k_.restore_rounds; round++) {
      if (found && best.norm() - d.norm() <= k_.shift_tol) break;
      if (shift_rows(c, d, add)) {
        best = d, found = true, R = add;
      } else {
        R.G.insert(R.G.end(), add.G.begin(), add.G.end()), R.b.insert(R.b.end(), add.b.begin(), add.b.end());
        R.lift.insert(R.lift.end(), add.lift.begin(), add.lift.end());
      }
      d = least_translation(R);
    }
    return found;
  }

  // Solver.restore_ground of one pose q, in place.
  void restore_ground(Ctx &c, double *q) const {
    std::copy_n(q, m_->nq, c.d->qpos);
    mj_kinematics(m_, c.d);
    Rows R;
    if (shift_rows(c, Vector3d::Zero(), R)) return;
    Rows up;
    up.b = R.lift, up.lift = R.lift;
    for (size_t i = 0; i < R.b.size(); i++) up.G.insert(up.G.end(), {0.0, 0.0, 1.0});
    const bool same = up.G == R.G && up.b == R.b;
    Vector3d best, other;
    bool found = descend(c, R, best);
    if (!same && descend(c, up, other) && (!found || other.norm() < best.norm())) best = other, found = true;
    if (!found) throw std::runtime_error("no root translation clears the ground");
    for (int a = 0; a < 3; a++) q[a] += best[a];
  }

  void slots(const mjData *d, Mat3 &p, Mat3 &r, Mat3 &n) const {
    p.resize(K_, 3), r.resize(K_, 3), n.resize(K_, 3);
    for (long k = 0; k < K_; k++) {
      const int64_t b = slot_bid_[size_t(k)];
      Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> R(d->xmat + 9 * b);
      r.row(k) = (R * slot_local_.row(k).transpose()).transpose();
      p.row(k) = Map<const Row3>(d->xpos + 3 * b) + r.row(k);
      n.row(k) = (R * slot_nlocal_.row(k).transpose()).transpose();
    }
  }

  struct Terms {   // solver.Terms
    double point = 0, normal = 0, smooth = 0, mesh = 0, gap = 0, ground_sum = 0, ground_max = 0, limit_sum = 0,
           limit_max = 0, tendon_sum = 0, tendon_max = 0, vel_sum = 0, vel_max = 0, contact_sum = 0, contact_max = 0,
           contact_cost = 0, coll_sum = 0, coll_max = 0, coll_min_dist = 0;
    long n_ground_rows = 0, n_coll_rows = 0;
    std::vector<double> frame_coll;
  };

  static nb::dict to_dict(const Terms &t) {
    nb::dict d;
    d["point"] = t.point, d["normal"] = t.normal, d["smooth"] = t.smooth, d["mesh"] = t.mesh, d["gap"] = t.gap;
    d["ground_sum"] = t.ground_sum, d["ground_max"] = t.ground_max, d["limit_sum"] = t.limit_sum;
    d["limit_max"] = t.limit_max, d["tendon_sum"] = t.tendon_sum, d["tendon_max"] = t.tendon_max;
    d["vel_sum"] = t.vel_sum, d["vel_max"] = t.vel_max, d["contact_sum"] = t.contact_sum;
    d["contact_max"] = t.contact_max, d["contact_cost"] = t.contact_cost, d["coll_sum"] = t.coll_sum;
    d["coll_max"] = t.coll_max, d["coll_min_dist"] = t.coll_min_dist, d["n_ground_rows"] = t.n_ground_rows;
    d["n_coll_rows"] = t.n_coll_rows, d["frame_coll"] = to_array(t.frame_coll, {t.frame_coll.size()});
    return d;
  }

  void check(const roto::In<-1, -1> &q) const {
    if (long(q.shape(0)) != T_ || long(q.shape(1)) != m_->nq) throw nb::value_error("Engine: q is not (T, nq)");
  }

  // Solver._pass: the terms of the poses q (T, nq) and, with Jacobians, the stages lin_ of the step QP at the trust
  // region delta and the second differences c_; collision queries stop at the cutoff. A pass without Jacobians (a
  // trial, or the terms of a pose) leaves c_ to the iterate: the step QPs of its iteration read it after the trials.
  Terms run_pass(const double *q, bool jac, double delta, double cutoff) {
    const long T = T_, nq = m_->nq, nv = nv_;
    const size_t nh = hinge_q_.size();
    Terms tm;
    tm.coll_min_dist = cutoff, tm.frame_coll.assign(size_t(T), 0.0);
    // second differences, joint, tendon and velocity ranges
    RowMat v(std::max(T - 1, 0L), nv);
    for (long t = 0; t + 1 < T; t++) mj_differentiatePos(m_, v.row(t).data(), 1.0, q + t * nq, q + (t + 1) * nq);
    RowMat c = RowMat::Zero(T, nv);
    for (long t = 1; t + 1 < T; t++) c.row(t) = v.row(t) - v.row(t - 1);
    for (long t = 0; t < T; t++) tm.smooth += 0.5 * lam_.dot(c.row(t).transpose().cwiseAbs2());
    if (jac) c_ = std::move(c);
    auto over = [](double e, double &sum, double &mx) {
      if (e > 0.0) sum += e, mx = std::max(mx, e);
    };
    for (long t = 0; t < T; t++) {
      const double *qt = q + t * nq;
      for (size_t h = 0; h < nh; h++) {
        over(std::max(hinge_lo_[long(h)] - qt[hinge_q_[h]], qt[hinge_q_[h]] - hinge_hi_[long(h)]), tm.limit_sum,
             tm.limit_max);
        if (t + 1 < T) over(std::fabs(qt[nq + hinge_q_[h]] - qt[hinge_q_[h]]) - vmax_[long(h)], tm.vel_sum, tm.vel_max);
      }
      for (long r = 0; r < ten_b_.size(); r++) {
        double a = ten_b_[r];
        for (size_t h = 0; h < nh; h++) a -= ten_Ah_(r, long(h)) * qt[hinge_q_[h]];
        over(a, tm.tendon_sum, tm.tendon_max);
      }
    }
    struct Out {
      double point, normal, mesh, gap, gsum, gmax, csum, cmax, cmin;
      VectorXd aP, aN;
      RowMat conC, conD;
    };
    std::vector<Out> o{size_t(T)};
    if (jac) lin_.assign(size_t(T), Stage());
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads_)
    for (long t = 0; t < T; t++) {
      Ctx &c = ctx_[size_t(omp_get_thread_num())];
      const double *qt = q + t * nq;
      eval(c, int(t), qt, jac, cutoff, cache_[size_t(t)]);
      const Frame &f = c.f;
      Out &x = o[size_t(t)];
      x.point = f.point, x.normal = f.normal, x.mesh = f.mesh, x.gap = f.gap;
      x.gsum = 0.0, x.gmax = 0.0;
      for (long i = 0; i < f.h.size(); i++) over(ground_margin_ - f.h[i], x.gsum, x.gmax);
      for (long i = 0; i < f.hull.dist.size(); i++) over(ground_margin_ - f.hull.dist[i], x.gsum, x.gmax);
      const VectorXd cv = (margin_ - f.coll.dist).cwiseMax(0.0);
      x.csum = cv.sum(), x.cmax = cv.size() ? cv.maxCoeff() : 0.0;
      x.cmin = f.coll.dist.size() ? f.coll.dist.minCoeff() : cutoff;
      // contact rows: the later side of the interval t-1 -> t and the earlier side of t -> t+1
      for (int later = 0; later < 2; later++) {
        const long k = later ? t - 1 : t;
        if (k < 0 || k >= T - 1) continue;
        const VecI &ks = con_slots_[size_t(k)];
        const RowMat &dirs = later ? con_tan_next_[size_t(k)] : con_tan_[size_t(k)];
        VectorXd &a = later ? x.aN : x.aP;
        RowMat &J = later ? x.conD : x.conC;
        a.resize(2 * long(ks.size()));
        if (jac) J.resize(2 * long(ks.size()), nv);
        for (long row = 0; row < a.size(); row++) {
          const Vector3d u = dirs.row(row);
          a[row] = u.dot(f.p.row(ks[size_t(row / 2)]));
          if (jac) slot_row(f, ks[size_t(row / 2)], later ? u : Vector3d(-u), J.row(row).data());
        }
      }
      if (!jac) continue;
      Stage &s = lin_[size_t(t)];
      s.H = f.H, s.g = f.g;
      s.lb.setConstant(nv, -INFINITY), s.ub.setConstant(nv, INFINITY);
      for (size_t h = 0; h < nh; h++)
        s.lb[hinge_d_[h]] = hinge_lo_[long(h)] - qt[hinge_q_[h]], s.ub[hinge_d_[h]] = hinge_hi_[long(h)] - qt[hinge_q_[h]];
      VectorXd lx, ux;
      box(s.lb, s.ub, delta, lx, ux);
      ground_rows(c, lx.data(), ux.data(), s);
      for (long i = 0; i < margin_.size(); i++)   // collision rows: the pairs within coll_near of their margin
        if (f.coll.dist[i] < margin_[i] + coll_near_) {
          coll_.gradient(c.d, f.jacp.data(), f.jacr.data(), nv, f.coll, i, c.tmp.data(), c.tmp.data() + nv);
          push_row(s.Cc, s.lc, c.tmp.data(), margin_[i] - f.coll.dist[i], nv);
          s.wc.push_back(w_coll_), s.pair.push_back(i);
        }
      s.ten = &ten_A_, s.lten = ten_b_;
      for (long r = 0; r < ten_b_.size(); r++)
        for (size_t h = 0; h < nh; h++) s.lten[r] -= ten_Ah_(r, long(h)) * qt[hinge_q_[h]];
      if (t + 1 < T) {
        s.vlo.resize(long(nh)), s.vhi.resize(long(nh));
        for (size_t h = 0; h < nh; h++) {
          const double dqh = qt[nq + hinge_q_[h]] - qt[hinge_q_[h]];
          s.vlo[long(h)] = -vmax_[long(h)] - dqh, s.vhi[long(h)] = vmax_[long(h)] - dqh;
        }
      }
    }
    for (long t = 0; t < T; t++) {
      const Out &x = o[size_t(t)];
      tm.point += x.point, tm.normal += x.normal, tm.mesh += x.mesh, tm.gap += x.gap;
      tm.ground_sum += x.gsum, tm.ground_max = std::max(tm.ground_max, x.gmax);
      tm.coll_sum += x.csum, tm.coll_max = std::max(tm.coll_max, x.cmax);
      tm.coll_min_dist = std::min(tm.coll_min_dist, x.cmin), tm.frame_coll[size_t(t)] = x.csum;
      if (t + 1 == T) continue;
      const VectorXd &w = con_w_[size_t(t)];
      Stage *s = jac ? &lin_[size_t(t)] : nullptr;
      if (s && w.size()) s->conC = x.conC, s->conD = o[size_t(t + 1)].conD, s->cgrad.resize(w.size()), s->ccurv.resize(w.size());
      for (long i = 0; i < w.size(); i++) {
        const double r = con_disp_[size_t(t)][i] - (o[size_t(t + 1)].aN[i] - x.aP[i]);
        double hg, hc;
        tm.contact_cost += huber(r, w[i], con_delta_, hg, hc);
        tm.contact_sum += std::fabs(r);
        if (con_full_[size_t(t)][size_t(i)]) tm.contact_max = std::max(tm.contact_max, std::fabs(r));
        if (s) s->cgrad[i] = hg, s->ccurv[i] = hc;
      }
    }
    if (!jac) return tm;
    // the exact gradient of the smoothness on the root rotation less its model in the step QP
    for (long t = 0; t + 1 < T; t++) {
      Eigen::Matrix<double, 3, 3, Eigen::RowMajor> A, B;
      mjd_subQuat(q + (t + 1) * nq + 3, q + t * nq + 3, A.data(), B.data());
      const Vector3d e = lam_.segment<3>(3).cwiseProduct((c_.row(t) - c_.row(t + 1)).segment<3>(3).transpose());
      lin_[size_t(t + 1)].g.segment<3>(3) += A.transpose() * e - e;
      lin_[size_t(t)].g.segment<3>(3) += B.transpose() * e + e;
    }
    for (const Stage &s : lin_) tm.n_ground_rows += long(s.ls.size() + s.lh.size()), tm.n_coll_rows += long(s.lc.size());
    return tm;
  }

  VecI hull_near(const Frame &f) const {
    VecI out;
    for (long i = 0; i < f.hull.dist.size(); i++)
      if (f.hull.dist[i] < ground_margin_ + ground_near_) out.push_back(i);
    return out;
  }

  // The measures of pose q at frame t into c.f; collision queries stop at the cutoff.
  void eval(Ctx &c, int t, const double *q, bool with_jac, double cutoff, std::array<Kept, 2> &kept) {
    mjData *d = c.d;
    double t0 = omp_get_wtime(), t1;
    auto lap = [&](int k) { t1 = omp_get_wtime(), c.sec[k] += t1 - t0, t0 = t1; };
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
    lap(0);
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
    lap(1);
    // interaction mesh: E = L (p - target) over its slots
    f.mesh = 0.0;
    if (w_mesh_ > 0.0) {
      const Csr &L = mesh_[size_t(t)];
      const long R = long(L.ptr.size()) - 1;
      const size_t M = mesh_sel_.size();
      c.E.resize(R, 3), c.off.resize(3 * M);
      for (size_t j = 0; j < M; j++)   // the slots of the mesh off their targets
        for (int a = 0; a < 3; a++) c.off[3 * j + size_t(a)] = f.p(mesh_sel_[j], a) - tg(mesh_sel_[j], a);
      double *E = c.E.data();
      for (long r = 0; r < R; r++) {
        double e0 = 0.0, e1 = 0.0, e2 = 0.0;
        for (int64_t k = L.ptr[size_t(r)]; k < L.ptr[size_t(r) + 1]; k++) {
          const double v = L.val[size_t(k)], *o = c.off.data() + 3 * L.idx[size_t(k)];
          e0 += v * o[0], e1 += v * o[1], e2 += v * o[2];
        }
        E[3 * r] = e0, E[3 * r + 1] = e1, E[3 * r + 2] = e2;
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
        for (size_t k = k0; k < k1; k++) {
          const Vector3d x = Ro.transpose() * (f.p.row(G.slot[k]) - o.pos.row(t)).transpose();
          double nl[3];
          const double dist = o.cells.distance(o.hull, x.data(), nl);
          c.gap_n.row(long(k)) = (Ro * Map<const Vector3d>(nl)).transpose();
          f.gap += huber(dist - G.target[k], G.w[k], con_delta_, hg, hc);
          c.gap_g.push_back(hg), c.gap_c.push_back(hc);
        }
      }
    }
    lap(2);
    // ground: floor samples and hull pairs within reach
    const double reach = ground_margin_ + ground_near_;
    ground_query(d, reach, f, Vector3d::Zero());
    hull_.query(m_, d, reach, PoseDist(), f.hull);
    lap(3);
    // collision pairs, from the kept queries of this frame's poses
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
    lap(4);
    if (!jac) return;
    f.jacp.assign(size_t(nb_ * 3 * nv), 0.0), f.jacr.assign(size_t(nb_ * 3 * nv), 0.0);
    for (int b = 1; b < nb_; b++) mj_jacBody(m_, d, f.jacp.data() + b * 3 * nv, f.jacr.data() + b * 3 * nv, b);
    lap(5);
    f.H = w_damp_ * MatrixXd::Identity(nv, nv);
    f.g = VectorXd::Zero(nv);
    // the lower triangle of H; its upper triangle is filled at the end
    for (int b = 1; b < nb_; b++) {
      if (M6[size_t(b)].isZero(0.0)) continue;
      M6[size_t(b)].bottomLeftCorner<3, 3>() = M6[size_t(b)].topRightCorner<3, 3>().transpose();
      // J6' M6 J6 on the dofs that move the body: the other columns of J6 are zero
      const std::vector<int> &dofs = body_dofs_[size_t(b)];
      const int nd = int(dofs.size());
      double *jc = c.tmp.data(), *tc = jc + 6 * nv;
      const double *Jp = f.jacp.data() + b * 3 * nv, *Jr = f.jacr.data() + b * 3 * nv;
      for (int a = 0; a < nd; a++) {
        Map<Eigen::Matrix<double, 6, 1>> col(jc + 6 * a);
        for (int r = 0; r < 3; r++) col[r] = Jp[r * nv + dofs[size_t(a)]], col[3 + r] = Jr[r * nv + dofs[size_t(a)]];
        Map<Eigen::Matrix<double, 6, 1>>(tc + 6 * a).noalias() = M6[size_t(b)] * col;
        f.g[dofs[size_t(a)]] += col.dot(g6[size_t(b)]);
      }
      for (int a = 0; a < nd; a++)
        for (int e = 0; e <= a; e++) {
          double v = 0.0;
          for (int r = 0; r < 6; r++) v += jc[6 * a + r] * tc[6 * e + r];
          f.H(dofs[size_t(a)], dofs[size_t(e)]) += v;
        }
    }
    auto slot_row = [&](long k, const Vector3d &u, double *out) {
      const int64_t b = slot_bid_[size_t(k)];
      point_row(f.jacp.data() + b * 3 * nv, f.jacr.data() + b * 3 * nv, nv, f.r.row(k).transpose(), u, out);
    };
    if (w_mesh_ > 0.0) {   // Gauss-Newton model of the mesh energy: E(dq) = E + L J dq
      const Csr &L = mesh_[size_t(t)];
      const long M = long(mesh_sel_.size()), R = long(L.ptr.size()) - 1;
      c.J.resize(3 * M, nv), c.JE.setZero(3 * R, nv);
      for (long j = 0; j < M; j++) {   // the rows of a slot: its velocity Jp + Jr x r
        const long k = mesh_sel_[size_t(j)];
        const int64_t b = slot_bid_[size_t(k)];
        const double *Jp = f.jacp.data() + b * 3 * nv, *Jr = f.jacr.data() + b * 3 * nv;
        const double rx = f.r(k, 0), ry = f.r(k, 1), rz = f.r(k, 2);
        double *__restrict o = c.J.data() + 3 * j * nv;
        for (long i = 0; i < nv; i++) {
          const double wx = Jr[i], wy = Jr[nv + i], wz = Jr[2 * nv + i];
          o[i] = Jp[i] + (wy * rz - wz * ry);
          o[nv + i] = Jp[nv + i] + (wz * rx - wx * rz);
          o[2 * nv + i] = Jp[2 * nv + i] + (wx * ry - wy * rx);
        }
      }
      const long w3 = 3 * nv;   // three rows of a slot, side by side
      for (long r = 0; r < R; r++) {
        double *__restrict je = c.JE.data() + r * w3;
        for (int64_t k = L.ptr[size_t(r)]; k < L.ptr[size_t(r) + 1]; k++) {
          const double v = L.val[size_t(k)], *js = c.J.data() + L.idx[size_t(k)] * w3;
          for (long i = 0; i < w3; i++) je[i] += v * js[i];
        }
      }
      f.g.noalias() += w_mesh_ * (c.JE.transpose() * Map<const VectorXd>(c.E.data(), 3 * R));
      c.JE *= std::sqrt(w_mesh_);
      roto::dense::syrk_ln(nv, 3 * R, c.JE.data(), nv, f.H.data(), nv, false, true);   // H += w JE' JE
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
      f.g.noalias() += c.J.topRows(row).transpose() * hg;
      for (long i = 0; i < row; i++) c.J.row(i) *= std::sqrt(hc[i]);
      roto::dense::syrk_ln(nv, row, c.J.data(), nv, f.H.data(), nv, false, true);   // H += J' diag(hc) J
    }
    for (long i = 0; i < nv; i++)
      for (long j = 0; j < i; j++) f.H(j, i) = f.H(i, j);
    lap(6);
  }

  // The ground distance of every floor sample (the bound of its body when the body is
  // beyond reach) and the (sample, box) pairs under reach.
  void ground_query(const mjData *d, double reach, Frame &f, const Vector3d &shift) const {
    const size_t B = fs_bodies_.size(), N = fs_bid_.size(), P = size_t(boxes_.rows());
    std::vector<double> low(B);
    for (size_t i = 0; i < B; i++) {
      double dmin = INFINITY, dd, g[3];
      for (size_t p = 0; p < P; p++) {
        const Vector3d o = Map<const Vector3d>(d->xpos + 3 * fs_bodies_[i]) + shift;
        box_distance(o.data(), boxes_.row(long(p)).data(), dd, g);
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
      const Vector3d x = Map<const Vector3d>(d->xpos + 3 * b) + shift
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

  // The pairs of f that no other pair of the same body, box and face dominates over
  // the step box [lx, ux] -> their positions, ascending (ground_undominated).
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
  struct Calm {   // an object at its filtered poses: its hull, pos (T, 3), rot (T, 9); the cells of its hull
    roto::HullTree hull;
    RowMat pos, rot;
    roto::HullCells cells;
  };

  const mjModel *m_ = nullptr;
  long nv_ = 0, T_ = 0, K_ = 0;
  std::vector<std::vector<int>> body_dofs_;   // per body the dofs that move it, ascending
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
  double w_mesh_ = 0;
  VecI mesh_sel_;
  std::vector<Csr> mesh_;
  std::vector<Gap> gap_;
  std::vector<Calm> calm_;
  VecI hinge_q_, hinge_d_, hull_box_, robot_geom_;
  VectorXd hinge_lo_, hinge_hi_, vmax_, ten_b_, lam_;
  RowMat ten_A_, ten_Ah_;
  double w_coll_ = 0, coll_margin_ = 0, distmax_ = 0;
  struct {
    double delta_max, delta_min, ftol, hard_tol, step_tol, raise_tol, warm_vel, hard_w, row_inset, clip_reach, shift_tol;
    int warm_iter, restore_rounds;
    std::vector<double> alphas;
  } k_;
  std::vector<Ctx> ctx_;
  int threads_ = 1;
  std::vector<Stage> lin_, soc_;   // the stages of the last assemble and of its second-order correction
  RowMat c_;                       // the second differences of the last assemble (T, nv)
  std::vector<std::pair<VecI, VecI>> missed_;   // per frame the (sample, box) and hull pairs the last trial missed
  std::vector<roto::QpStage> qs_;
  roto::BandQp qp_;
  double sec_qp_ = 0.0;
  roto::QpOut out_;
  std::vector<std::array<Kept, 2>> cache_;                 // the collision queries kept per frame: of the SQP
  std::vector<std::vector<std::array<Kept, 2>>> wcache_;   // and of each concurrent pass of the warm start
};

// ------------------------------------------------------------------------------------- the kernels by themselves
using roto::In;
using roto::Ints;

// roto::BandQp::solve of T stages of n steps from stacked arrays: H (T, n, n), g, lx, ux (T, n); lam (n) and c
// (T, n), the second differences (T = 1: unused); hinge, the dofs of the velocity rows vlo, vhi (T - 1, hinges); the
// contact rows conC, conD (rows, n), con_grad, con_curv of stage t at con_off[t] .. con_off[t + 1], the hard rows and
// the L1 rows likewise -> (x (T, n), status, iterations, multipliers of the lower and upper box sides (T, n) and of
// the hard rows, (stationarity, inequality and complementarity residuals)), on `threads` threads.
nb::tuple band_qp(In<-1, -1, -1> H, In<-1, -1> g, In<-1> lam, In<-1, -1> c, In<-1, -1> lx, In<-1, -1> ux, Ints hinge,
                  In<-1, -1> vlo, In<-1, -1> vhi, Ints con_off, In<-1, -1> conC, In<-1, -1> conD, In<-1> con_grad,
                  In<-1> con_curv, Ints hard_off, In<-1, -1> hardC, In<-1> hardl, Ints soft_off, In<-1, -1> softC,
                  In<-1> softl, In<-1> softw, int threads) {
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
    roto::BandQp qp;
    qp.threads = threads;
    qp.solve(st, T > 2 ? &lamv : nullptr, T > 2 ? &cm : nullptr, std::vector<int64_t>(hinge.data(), hinge.data() + nh),
             roto::QpArgs(), out);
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
// (distance (n), normal (n, 3)), on `threads` threads (roto::HullTree::distance). cell > 0: through a grid of cells
// of that edge (roto::HullCells), which takes no far.
nb::tuple hull_distance(In<-1, 3> x, double far, In<-1, 3> nrm, In<-1> off, In<-1, 3, 3> tri, int threads,
                        double cell) {
  const size_t n = x.shape(0), F = nrm.shape(0);
  if (!F || off.shape(0) != F || tri.shape(0) != F) throw nb::value_error("hull_distance: the face arrays differ in length");
  const roto::HullTree tree(std::vector<double>(nrm.data(), nrm.data() + 3 * F), std::vector<double>(off.data(), off.data() + F),
                            std::vector<double>(tri.data(), tri.data() + 9 * F));
  const roto::HullCells cells = cell > 0.0 ? roto::HullCells(tree, cell) : roto::HullCells();
  roto::Out dist = roto::new_array({n}), normal = roto::new_array({n, size_t(3)});
  const double *xs = x.data();
  double *ds = dist.data(), *ns = normal.data();
  {
    nb::gil_scoped_release release;
#pragma omp parallel for schedule(static, 256) num_threads(std::max(threads, 1)) if (threads > 1 && n > 4096)
    for (size_t i = 0; i < n; i++)
      ds[i] = cell > 0.0 ? cells.distance(tree, xs + 3 * i, ns + 3 * i) : tree.distance(xs + 3 * i, ns + 3 * i, far);
  }
  return nb::make_tuple(dist, normal);
}

// collision.CollisionPairs.query: the distances of the body pairs `flat` (CollisionPairs.flat) in the pose of data
// (after mj_kinematics), capped at the cutoff -> (dist (P), witness points p1 and p2 (P, 3), lower bounds (P),
// gradients d dist / dq (P, nv)).
nb::tuple pair_distances(uintptr_t model, uintptr_t data, nb::dict flat, double cutoff) {
  const mjModel *m = reinterpret_cast<const mjModel *>(model);
  mjData *d = reinterpret_cast<mjData *>(data);
  const PairSet set(flat);
  PoseDist out;
  set.query(m, d, cutoff, PoseDist(), out);
  const size_t P = set.size(), nv = size_t(m->nv);
  mj_comPos(m, d);
  std::vector<double> jacp(size_t(m->nbody) * 3 * nv, 0.0), jacr(jacp.size(), 0.0), tmp(nv);
  for (int b = 1; b < m->nbody; b++) mj_jacBody(m, d, jacp.data() + b * 3 * nv, jacr.data() + b * 3 * nv, b);
  roto::Out dist = roto::new_array({P}), p1 = roto::new_array({P, size_t(3)}), p2 = roto::new_array({P, size_t(3)}),
            lower = roto::new_array({P}), grad = roto::new_array({P, nv});
  std::copy_n(out.dist.data(), P, dist.data()), std::copy_n(out.lower.data(), P, lower.data());
  std::copy_n(out.p1.data(), 3 * P, p1.data()), std::copy_n(out.p2.data(), 3 * P, p2.data());
  for (size_t i = 0; i < P; i++)
    set.gradient(d, jacp.data(), jacr.data(), long(nv), out, long(i), grad.data() + i * nv, tmp.data());
  return nb::make_tuple(dist, p1, p2, lower, grad);
}

// retarget.contacts.huber of n residuals r with slopes w -> (value, gradient, curvature).
nb::tuple huber_rows(In<-1> r, In<-1> w, double delta) {
  const size_t n = r.shape(0);
  if (w.shape(0) != n) throw nb::value_error("huber: one slope per residual");
  roto::Out v = roto::new_array({n}), g = roto::new_array({n}), c = roto::new_array({n});
  for (size_t i = 0; i < n; i++) v.data()[i] = huber(r.data()[i], w.data()[i], delta, g.data()[i], c.data()[i]);
  return nb::make_tuple(v, g, c);
}

}  // namespace

void bind_engine(nb::module_ &m) {
  using nb::arg;
  m.def("band_qp", &band_qp, "The step QP of stacked stages (ocp.solve_step).");
  m.def("hull_distance", &hull_distance, arg("x"), arg("far"), arg("nrm"), arg("off"), arg("tri"), arg("threads") = 1,
        arg("cell") = 0.0, "hull.Hull.signed_distance -> (dist (n,), normal (n, 3)).");
  m.def("pair_distances", &pair_distances, arg("model"), arg("data"), arg("flat"), arg("cutoff"),
        "collision.CollisionPairs.query -> (dist, p1, p2, lower, grad).");
  m.def("huber", &huber_rows, arg("r"), arg("w"), arg("delta"), "retarget.contacts.huber of 1-D r and w.");
  nb::class_<Engine>(m, "Engine")
      .def(nb::init<nb::dict>())
      .def("frame", &Engine::frame)
      .def("assemble", &Engine::assemble)
      .def("evaluate", &Engine::evaluate)
      .def("step_qp", &Engine::step_qp)
      .def("trial", &Engine::trial)
      .def("add_missed", &Engine::add_missed)
      .def("add_trial_rows", &Engine::add_trial_rows)
      .def("correct", &Engine::correct)
      .def("stages", &Engine::stages, nb::arg("soc") = false)
      .def("second_differences", &Engine::second_differences)
      .def("frame_solve", &Engine::frame_solve)
      .def("frame_merit", &Engine::frame_merit)
      .def("frame_start", &Engine::frame_start)
      .def("sequential", &Engine::sequential)
      .def("pick_terms", &Engine::pick_terms)
      .def("restore", &Engine::restore)
      .def("clip", &Engine::clip)
      .def("qp_counts", &Engine::qp_counts)
      .def("seconds", &Engine::seconds)
      .def("set_threads", &Engine::set_threads);
}
