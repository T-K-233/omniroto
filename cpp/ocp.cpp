// HPIPM OCP QP and dense QP of ocp.solve_step and ocp.solve_frame_qp, with the step boxes and reachable hard rows.
// Fields reach HPIPM's setters as column-major copies. An object's memory grows to its largest QP and is reused.
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <hpipm_common.h>
#include <hpipm_d_dense_qp.h>
#include <hpipm_d_dense_qp_dim.h>
#include <hpipm_d_dense_qp_ipm.h>
#include <hpipm_d_dense_qp_sol.h>
#include <hpipm_d_ocp_qp.h>
#include <hpipm_d_ocp_qp_dim.h>
#include <hpipm_d_ocp_qp_ipm.h>
#include <hpipm_d_ocp_qp_sol.h>

#include "bind.hpp"
#include "fp.hpp"

namespace {

using Any = nb::ndarray<nb::ro, nb::device::cpu>;
using roto::Ints;
using Mat = roto::In<-1, -1>;
using Vec = roto::In<-1>;

char *name(const std::string &s) { return const_cast<char *>(s.c_str()); }

// buf as n zero bytes. A buffer of less capacity is freed before its successor of n + n / 4 bytes is allocated, so the
// memory of two QPs never coexists and a slightly larger QP reuses the buffer; untouched capacity takes no RSS.
void zeroed(std::vector<char> &buf, size_t n) {
  if (n > buf.capacity()) {
    std::vector<char>().swap(buf);
    buf.reserve(n + n / 4);
  }
  buf.assign(n, 0);
}

// value in column-major order (np.ravel(value, 'F')): int for the idx* fields, double for the others.
void *column_major(const std::string &field, const Any &v) {
  thread_local std::vector<double> d;
  thread_local std::vector<int> i;
  if (v.ndim() > 2) throw nb::value_error("an HPIPM field takes a scalar, vector or matrix");
  size_t rows = v.ndim() > 0 ? v.shape(0) : 1, cols = v.ndim() > 1 ? v.shape(1) : 1;
  int64_t s0 = v.ndim() > 0 ? v.stride(0) : 0, s1 = v.ndim() > 1 ? v.stride(1) : 0;
  const nb::dlpack::dtype t = v.dtype();
  if (t != nb::dtype<double>() && t != nb::dtype<int32_t>())
    throw nb::type_error("an HPIPM field takes float64 or int32 entries");
  auto at = [&](size_t r, size_t c) -> double {
    int64_t k = static_cast<int64_t>(r) * s0 + static_cast<int64_t>(c) * s1;
    if (t == nb::dtype<double>()) return static_cast<const double *>(v.data())[k];
    return static_cast<const int32_t *>(v.data())[k];
  };
  bool is_int = field.compare(0, 3, "idx") == 0;
  if (is_int) i.resize(rows * cols); else d.resize(rows * cols);
  for (size_t c = 0; c < cols; c++)
    for (size_t r = 0; r < rows; r++) {
      if (is_int) i[c * rows + r] = static_cast<int>(at(r, c)); else d[c * rows + r] = at(r, c);
    }
  return is_int ? static_cast<void *>(i.data()) : static_cast<void *>(d.data());
}

// Solver arguments {name: value} set in order: the arguments that both HPIPM solvers take, each cast to the type of
// its HPIPM field (int or double).
template <class Set>
void set_args(const nb::dict &args, Set set) {
  static const char *const ints[] = {"iter_max", "warm_start", "pred_corr", "cond_pred_corr", "comp_res_exit",
                                     "comp_res_pred", "split_step", "t_lam_min"};
  static const char *const reals[] = {"alpha_min", "mu0", "tol_stat", "tol_eq", "tol_ineq", "tol_comp", "tol_dual_gap",
                                      "reg_prim", "lam_min", "t_min", "tau_min", "lam0_min", "t0_min"};
  for (auto [k, v] : args) {
    std::string field = nb::cast<std::string>(k);
    if (std::find(std::begin(ints), std::end(ints), field) != std::end(ints)) {
      int x = nb::cast<int>(v);
      set(name(field), &x);
    } else if (std::find(std::begin(reals), std::end(reals), field) != std::end(reals)) {
      double x = nb::cast<double>(v);
      set(name(field), &x);
    } else {
      throw nb::value_error(("unknown solver argument " + field).c_str());
    }
  }
}

// A value of the last solve: status, iter (int) or max_res_stat, max_res_eq, max_res_ineq, max_res_comp, obj,
// dual_gap (float).
template <class Get>
nb::object ipm_value(const std::string &field, Get get) {
  if (field == "status" || field == "iter") {
    int x = 0;
    get(name(field), &x);
    return nb::int_(x);
  }
  if (field == "max_res_stat" || field == "max_res_eq" || field == "max_res_ineq" || field == "max_res_comp" ||
      field == "obj" || field == "dual_gap") {
    double x = 0.0;
    get(name(field), &x);
    return nb::float_(x);
  }
  throw nb::value_error(("unknown solver field " + field).c_str());
}

// ocp.box of n dofs: lx = max(lb, -delta), ux = min(ub, delta); where lx > ux, ux = lx if lb > 0, then lx = ux if
// ub < 0.
nb::tuple box(const Vec &lb, const Vec &ub, double delta) {
  size_t n = lb.shape(0);
  if (ub.shape(0) != n) throw nb::value_error("box: lb and ub differ in length");
  roto::Out lx = roto::new_array({n}), ux = roto::new_array({n});
  for (size_t i = 0; i < n; i++) {
    double l = lb.data()[i], u = ub.data()[i];
    double a = roto::fp::maximum(l, -delta), b = roto::fp::minimum(u, delta);
    bool bad = a > b;
    if (bad && l > 0.0) b = a;
    if (bad && u < 0.0) a = b;
    lx.data()[i] = a;
    ux.data()[i] = b;
  }
  return nb::make_tuple(lx, ux);
}

// ocp.reachable: the bounds lo (nf) of the rows C dq >= lo (C (nf, nv)) moved into reach of the box [lx, ux]. r_max
// (r_min) is the row sum of max (min) (C_j lx_j, C_j ux_j); lo > r_max becomes r_max - inset (r_max - r_min).
roto::Out reachable_rows(const Mat &C, const Vec &lo, const Vec &lx, const Vec &ux, double inset) {
  size_t nf = C.shape(0), nv = C.shape(1);
  if (lo.shape(0) != nf || lx.shape(0) != nv || ux.shape(0) != nv)
    throw nb::value_error("reachable_rows: shapes differ");
  roto::Out out = roto::new_array({nf});
  std::vector<double> hi(nv), low(nv);
  for (size_t i = 0; i < nf; i++) {
    for (size_t j = 0; j < nv; j++) {
      double p = C.data()[i * nv + j] * lx.data()[j], q = C.data()[i * nv + j] * ux.data()[j];
      hi[j] = roto::fp::maximum(p, q);
      low[j] = roto::fp::minimum(p, q);
    }
    double r_max = roto::fp::row_sum(hi.data(), long(nv)), r_min = roto::fp::row_sum(low.data(), long(nv));
    out.data()[i] = lo.data()[i] > r_max ? r_max - inset * (r_max - r_min) : lo.data()[i];
  }
  return out;
}

// The OCP QP of N + 1 stages, its solution and its interior-point solver.
class OcpQp {
 public:
  // QP, solution and workspace of these per-stage dimensions; solver mode SPEED, then args in order.
  void build(const std::vector<int> &nx, const std::vector<int> &nu, const std::vector<int> &nbx,
             const std::vector<int> &nbu, const std::vector<int> &ng, const std::vector<int> &ns,
             const nb::dict &args) {
    const std::vector<int> *dims[] = {&nx, &nu, &nbx, &nbu, &ng, &ns};
    const char *names[] = {"nx", "nu", "nbx", "nbu", "ng", "ns"};
    if (nx.empty()) throw nb::value_error("OcpQp.build: no stages");
    for (const auto *d : dims)
      if (d->size() != nx.size()) throw nb::value_error("OcpQp.build: the dimension lists differ in length");
    built_ = false;
    N_ = static_cast<int>(nx.size()) - 1;
    dim_ = {};
    zeroed(dim_mem_, d_ocp_qp_dim_memsize(N_));
    d_ocp_qp_dim_create(N_, &dim_, dim_mem_.data());
    for (int k = 0; k <= N_; k++)
      for (int f = 0; f < 6; f++) d_ocp_qp_dim_set(const_cast<char *>(names[f]), k, (*dims[f])[k], &dim_);
    arg_ = {};
    zeroed(arg_mem_, d_ocp_qp_ipm_arg_memsize(&dim_));
    d_ocp_qp_ipm_arg_create(&dim_, &arg_, arg_mem_.data());
    d_ocp_qp_ipm_arg_set_default(SPEED, &arg_);
    set_args(args, [&](char *f, void *x) { d_ocp_qp_ipm_arg_set(f, x, &arg_); });
    size_t mq = d_ocp_qp_memsize(&dim_), ms = d_ocp_qp_sol_memsize(&dim_), mw = d_ocp_qp_ipm_ws_memsize(&dim_, &arg_);
    zeroed(mem_, mq + ms + mw);
    qp_ = {};
    sol_ = {};
    ws_ = {};
    d_ocp_qp_create(&dim_, &qp_, mem_.data());
    d_ocp_qp_sol_create(&dim_, &sol_, mem_.data() + mq);
    d_ocp_qp_ipm_ws_create(&dim_, &arg_, &ws_, mem_.data() + mq + ms);
    built_ = true;
  }

  void solve() {
    check(0);
    d_ocp_qp_ipm_solve(&qp_, &sol_, &arg_, &ws_);
  }

  // The first nv entries of x of every stage -> (N + 1, nv), the step of ocp.solve_step.
  roto::Out steps(size_t nv) {
    check(0);
    roto::Out out = roto::new_array({size_t(N_) + 1, nv});
    std::vector<double> x;
    for (int k = 0; k <= N_; k++) {
      int nx = 0;
      d_ocp_qp_dim_get_nx(&dim_, k, &nx);
      if (size_t(nx) < nv) throw nb::value_error("OcpQp.steps: a stage holds fewer than nv states");
      x.resize(size_t(nx));
      d_ocp_qp_sol_get(name("x"), k, &sol_, x.data());
      std::copy_n(x.data(), nv, out.data() + size_t(k) * nv);
    }
    return out;
  }

  // Slope of ocp.solve_step: the sum over stages k of (sum of lam_lbx where lb_k <= -delta + sum of lam_ubx where
  // ub_k >= delta) / scale, each inner sum in numpy's order (0 for none).
  double slope(const std::vector<Vec> &lb, const std::vector<Vec> &ub, double delta, double scale) {
    check(0);
    if (lb.size() != size_t(N_) + 1 || ub.size() != lb.size())
      throw nb::value_error("OcpQp.slope: one bound per stage");
    double out = 0.0;
    std::vector<double> lam, sel;
    auto sum = [&](const char *field, int k, const Vec &b, bool lower) {
      int n = 0;
      d_ocp_qp_dim_get_nbx(&dim_, k, &n);
      if (b.shape(0) != size_t(n)) throw nb::value_error("OcpQp.slope: bounds differ from the state boxes");
      lam.resize(size_t(n));
      if (n) d_ocp_qp_sol_get(name(field), k, &sol_, lam.data());
      sel.clear();
      for (int i = 0; i < n; i++)
        if (lower ? b.data()[i] <= -delta : b.data()[i] >= delta) sel.push_back(lam[size_t(i)]);
      return sel.empty() ? 0.0 : roto::fp::row_sum(sel.data(), long(sel.size()));
    };
    for (int k = 0; k <= N_; k++) {
      double a = sum("lam_lbx", k, lb[size_t(k)], true), b = sum("lam_ubx", k, ub[size_t(k)], false);
      out = out + (a + b) / scale;
    }
    return out;
  }

  nb::object info(const std::string &field) {
    check(0);
    return ipm_value(field, [&](char *f, void *x) { d_ocp_qp_ipm_get(f, &ws_, x); });
  }

  // Stage k of ocp._fill (stage layout: ocp.py): cost blocks Q, S, R, q, r from scale * H, scale * g, the smoothness
  // weights lam with second difference c (0 < k < N) and the contact products E'Ew, D'Ew, D'Dc, E'grad, D'grad; the
  // boxes, velocity rows, and hard (ground, tendon) and collision rows with bounds and slack weights. full also writes
  // the dynamics, masks and indices.
  void fill_stage(int k, bool full, double scale, const Mat &H, const Vec &g, const Vec &lam, std::optional<Vec> c,
                  std::optional<nb::tuple> contact, const Vec &lx, const Vec &ux, std::optional<Ints> idxbu,
                  std::optional<Vec> vel_lo, std::optional<Vec> vel_hi, const Mat &C_hard, const Vec &l_hard,
                  const Mat &C_coll, const Vec &l_coll, const Vec &w_coll) {
    check(k);
    const size_t nv = H.shape(0), nx = (k == 0 || k == N_) ? nv : 2 * nv, nf = C_hard.shape(0),
                 ni = C_coll.shape(0), ng = nf + ni;
    const bool mid = k > 0 && k < N_;
    if (H.shape(1) != nv || g.shape(0) != nv || lam.shape(0) != nv || lx.shape(0) != nv || ux.shape(0) != nv ||
        (nf && C_hard.shape(1) != nv) || (ni && C_coll.shape(1) != nv) || l_hard.shape(0) != nf ||
        l_coll.shape(0) != ni || w_coll.shape(0) != ni || (mid && (!c || c->shape(0) != nv)))
      throw nb::value_error("OcpQp.fill_stage: shapes differ");
    int bx = 0, bu = 0, bg = 0, bs = 0;   // the dimensions stage k is built with
    d_ocp_qp_dim_get_nx(&dim_, k, &bx);
    d_ocp_qp_dim_get_nbu(&dim_, k, &bu);
    d_ocp_qp_dim_get_ng(&dim_, k, &bg);
    d_ocp_qp_dim_get_ns(&dim_, k, &bs);
    const size_t nbu = idxbu ? idxbu->shape(0) : 0;
    if (size_t(bx) != nx || size_t(bu) != nbu || size_t(bg) != ng || size_t(bs) != ni ||
        (idxbu && (!vel_lo || !vel_hi || vel_lo->shape(0) != nbu || vel_hi->shape(0) != nbu)))
      throw nb::value_error("OcpQp.fill_stage: the arrays differ from the dimensions of the built stage");
    auto M = [](const Mat &a, size_t i, size_t j) { return a.data()[i * a.shape(1) + j]; };
    if (k < N_ && full) {
      size_t nx1 = k + 1 == N_ ? nv : 2 * nv;
      std::vector<double> A(nx1 * nx, 0.0), B(nx1 * nv, 0.0);
      for (size_t i = 0; i < nv; i++) A[i * nx + i] = 1.0;
      for (size_t i = 0; i < nx1; i++) B[i * nv + i % nv] = 1.0;
      set_mat("A", k, nx1, nx, A.data());
      set_mat("B", k, nx1, nv, B.data());
    }
    std::vector<double> Q(nx * nx, 0.0), q(nx, 0.0);
    for (size_t i = 0; i < nv; i++) {
      for (size_t j = 0; j < nv; j++) Q[i * nx + j] = 0.0 + scale * M(H, i, j);
      q[i] = 0.0 + scale * g.data()[i];
    }
    if (k < N_) {
      std::vector<double> S(nv * nx, 0.0), R(nv * nv, 0.0), r(nv, 0.0);
      if (mid)
        for (size_t i = 0; i < nv; i++) {
          for (size_t j = 0; j < nv; j++) {
            double L = i == j ? lam.data()[i] : 0.0;   // np.diag(lam)
            Q[(nv + i) * nx + nv + j] = 0.0 + L;
            S[i * nx + nv + j] = 0.0 - L;
            R[i * nv + j] = 0.0 + L;
          }
          double lc = lam.data()[i] * c->data()[i];
          q[nv + i] = 0.0 - lc;
          r[i] = 0.0 + lc;
        }
      if (contact) {
        if (contact->size() != 5) throw nb::value_error("OcpQp.fill_stage: contact holds five products");
        Mat EtEw = nb::cast<Mat>((*contact)[0]), DtEw = nb::cast<Mat>((*contact)[1]),
            DtDc = nb::cast<Mat>((*contact)[2]);
        Vec Etg = nb::cast<Vec>((*contact)[3]), Dtg = nb::cast<Vec>((*contact)[4]);
        for (const Mat *a : {&EtEw, &DtEw, &DtDc})
          if (a->shape(0) != nv || a->shape(1) != nv) throw nb::value_error("OcpQp.fill_stage: shapes differ");
        if (Etg.shape(0) != nv || Dtg.shape(0) != nv) throw nb::value_error("OcpQp.fill_stage: shapes differ");
        for (size_t i = 0; i < nv; i++) {
          for (size_t j = 0; j < nv; j++) {
            Q[i * nx + j] = Q[i * nx + j] + M(EtEw, i, j);
            S[i * nx + j] = S[i * nx + j] + M(DtEw, i, j);
            R[i * nv + j] = R[i * nv + j] + M(DtDc, i, j);
          }
          q[i] = q[i] - Etg.data()[i];
          r[i] = r[i] - Dtg.data()[i];
        }
      }
      set_mat("S", k, nv, nx, S.data());
      set_mat("R", k, nv, nv, R.data());
      set_vec("r", k, r.data());
      if (idxbu) {
        if (full) set_idx("idxbu", k, idxbu->data(), idxbu->shape(0));
        set_vec("lbu", k, vel_lo.value().data());
        set_vec("ubu", k, vel_hi.value().data());
      }
    }
    set_mat("Q", k, nx, nx, Q.data());
    set_vec("q", k, q.data());
    if (full) {
      std::vector<int64_t> idx(nv);
      for (size_t i = 0; i < nv; i++) idx[i] = int64_t(i);
      set_idx("idxbx", k, idx.data(), nv);
    }
    set_vec("lx", k, lx.data());
    set_vec("ux", k, ux.data());
    if (!ng) return;
    std::vector<double> C(ng * nx, 0.0), lg(ng, -1.0), z(ni, scale);
    for (size_t i = 0; i < nf; i++) {
      for (size_t j = 0; j < nv; j++) C[i * nx + j] = M(C_hard, i, j);
      lg[i] = l_hard.data()[i];
    }
    for (size_t i = 0; i < ni; i++) {
      for (size_t j = 0; j < nv; j++) C[(nf + i) * nx + j] = M(C_coll, i, j);
      lg[nf + i] = l_coll.data()[i];
      z[i] = scale * w_coll.data()[i];
    }
    set_mat("C", k, ng, nx, C.data());
    set_vec("lg", k, lg.data());
    if (full) {
      std::vector<double> zeros(ng, 0.0);
      set_vec("ug", k, zeros.data());
      set_vec("ug_mask", k, zeros.data());
      if (ni) {
        size_t nb = (idxbu ? idxbu->shape(0) : 0) + nv + ng;
        std::vector<int64_t> rev(nb, -1);
        for (size_t i = 0; i < ni; i++) rev[nb - ni + i] = int64_t(i);
        set_idx("idxs_rev", k, rev.data(), nb);
      }
    }
    if (ni) {
      set_vec("zl", k, z.data());
      set_vec("zu", k, z.data());
    }
  }

 private:
  // d_ocp_qp_set of a row-major (rows, cols) matrix (copied column-major), a vector, an index vector
  void set_mat(const char *field, int k, size_t rows, size_t cols, const double *rm) {
    cm_.resize(rows * cols);
    for (size_t j = 0; j < cols; j++)
      for (size_t i = 0; i < rows; i++) cm_[j * rows + i] = rm[i * cols + j];
    d_ocp_qp_set(const_cast<char *>(field), k, cm_.data(), &qp_);
  }
  void set_vec(const char *field, int k, const double *v) {
    d_ocp_qp_set(const_cast<char *>(field), k, const_cast<double *>(v), &qp_);
  }
  void set_idx(const char *field, int k, const int64_t *v, size_t n) {
    ints_.assign(v, v + n);
    d_ocp_qp_set(const_cast<char *>(field), k, ints_.data(), &qp_);
  }
  std::vector<double> cm_;
  std::vector<int> ints_;
  void check(int stage) const {
    if (!built_) throw nb::value_error("OcpQp: call build first");
    if (stage < 0 || stage > N_) throw nb::index_error("OcpQp: stage out of range");
  }
  bool built_ = false;
  int N_ = 0;
  struct d_ocp_qp_dim dim_ {};
  struct d_ocp_qp_ipm_arg arg_ {};
  struct d_ocp_qp qp_ {};
  struct d_ocp_qp_sol sol_ {};
  struct d_ocp_qp_ipm_ws ws_ {};
  std::vector<char> dim_mem_, arg_mem_, mem_;
};

// The dense QP, its solution and its interior-point solver.
class DenseQp {
 public:
  DenseQp(int nv, int nb, int ng, int ns, const nb::dict &args) {
    const char *names[] = {"nv", "nb", "ng", "ns"};
    int dims[] = {nv, nb, ng, ns};
    dim_mem_.assign(d_dense_qp_dim_memsize(), 0);
    d_dense_qp_dim_create(&dim_, dim_mem_.data());
    for (int f = 0; f < 4; f++) d_dense_qp_dim_set(const_cast<char *>(names[f]), dims[f], &dim_);
    arg_mem_.assign(d_dense_qp_ipm_arg_memsize(&dim_), 0);
    d_dense_qp_ipm_arg_create(&dim_, &arg_, arg_mem_.data());
    d_dense_qp_ipm_arg_set_default(SPEED, &arg_);
    set_args(args, [&](char *f, void *x) { d_dense_qp_ipm_arg_set(f, x, &arg_); });
    size_t mq = d_dense_qp_memsize(&dim_), ms = d_dense_qp_sol_memsize(&dim_),
           mw = d_dense_qp_ipm_ws_memsize(&dim_, &arg_);
    mem_.assign(mq + ms + mw, 0);
    d_dense_qp_create(&dim_, &qp_, mem_.data());
    d_dense_qp_sol_create(&dim_, &sol_, mem_.data() + mq);
    d_dense_qp_ipm_ws_create(&dim_, &arg_, &ws_, mem_.data() + mq + ms);
  }

  // d_dense_qp_set of a field of the size the dimensions give it.
  void set(const std::string &field, const Any &value) {
    int v = 0, b = 0, g = 0, s = 0;
    d_dense_qp_dim_get_nv(&dim_, &v);
    d_dense_qp_dim_get_nb(&dim_, &b);
    d_dense_qp_dim_get_ng(&dim_, &g);
    d_dense_qp_dim_get_ns(&dim_, &s);
    const std::pair<const char *, int> sizes[] = {
        {"H", v * v}, {"g", v}, {"C", g * v}, {"lb", b}, {"ub", b}, {"idxb", b}, {"lg", g}, {"ug", g},
        {"ug_mask", g}, {"zl", s}, {"zu", s}, {"idxs_rev", b + g}};
    for (const auto &[f, n] : sizes)
      if (field == f) {
        if (value.size() != size_t(n))
          throw nb::value_error(("DenseQp.set: " + field + " takes " + std::to_string(n) + " entries").c_str());
        d_dense_qp_set(name(field), column_major(field, value), &qp_);
        return;
      }
    throw nb::value_error(("DenseQp.set: unknown field " + field).c_str());
  }

  void solve() { d_dense_qp_ipm_solve(&qp_, &sol_, &arg_, &ws_); }

  // A solution vector: v, lam_lb, lam_ub, lam_lg.
  roto::Out get(const std::string &field) {
    int n = 0;
    if (field == "v") d_dense_qp_dim_get_nv(&dim_, &n);
    else if (field == "lam_lb" || field == "lam_ub") d_dense_qp_dim_get_nb(&dim_, &n);
    else if (field == "lam_lg") d_dense_qp_dim_get_ng(&dim_, &n);
    else throw nb::value_error(("DenseQp.get: unknown field " + field).c_str());
    roto::Out out = roto::new_array({static_cast<size_t>(n)});
    if (n) d_dense_qp_sol_get(name(field), &sol_, out.data());
    return out;
  }

  nb::object info(const std::string &field) {
    return ipm_value(field, [&](char *f, void *x) { d_dense_qp_ipm_get(f, &ws_, x); });
  }

 private:
  struct d_dense_qp_dim dim_ {};
  struct d_dense_qp_ipm_arg arg_ {};
  struct d_dense_qp qp_ {};
  struct d_dense_qp_sol sol_ {};
  struct d_dense_qp_ipm_ws ws_ {};
  std::vector<char> dim_mem_, arg_mem_, mem_;
};

}  // namespace

void bind_ocp(nb::module_ &m) {
  using nb::arg;
  m.def("box", &box, arg("lb"), arg("ub"), arg("delta"), "ocp.box.");
  m.def("reachable_rows", &reachable_rows, arg("C"), arg("lo"), arg("lx"), arg("ux"), arg("inset"),
        "The hard-row bounds that a step box reaches (ocp.reachable).");
  nb::class_<OcpQp>(m, "OcpQp", "HPIPM's OCP QP, solution and solver.")
      .def(nb::init<>())
      .def("build", &OcpQp::build, arg("nx"), arg("nu"), arg("nbx"), arg("nbu"), arg("ng"), arg("ns"), arg("args"),
           "New objects of these per-stage dimensions with solver mode speed and the solver arguments args.")
      .def("solve", &OcpQp::solve, nb::call_guard<nb::gil_scoped_release>(), "Solve from a cold start.")
      .def("info", &OcpQp::info, arg("field"), "status, iter or a residual of the last solve.")
      .def("steps", &OcpQp::steps, arg("nv"), "The first nv entries of x of every stage -> (N + 1, nv).")
      .def("slope", &OcpQp::slope, arg("lb"), arg("ub"), arg("delta"), arg("scale"),
           "The trust-region slope of ocp.solve_step from the state-box multipliers.")
      .def("fill_stage", &OcpQp::fill_stage, arg("k"), arg("full"), arg("scale"), arg("H"), arg("g"), arg("lam"),
           arg("c").none(), arg("contact").none(), arg("lx"), arg("ux"), arg("idxbu").none(), arg("vel_lo").none(),
           arg("vel_hi").none(), arg("C_hard"), arg("l_hard"), arg("C_coll"), arg("l_coll"), arg("w_coll"),
           "Stage k of ocp._fill: every field of that stage.");
  nb::class_<DenseQp>(m, "DenseQp", "HPIPM's dense QP, solution and solver.")
      .def(nb::init<int, int, int, int, const nb::dict &>(), arg("nv"), arg("nb"), arg("ng"), arg("ns"), arg("args"),
           "Objects of these dimensions with solver mode speed and the solver arguments args.")
      .def("set", &DenseQp::set, arg("field"), arg("value"),
           "d_dense_qp_set of a field, from value in column-major order.")
      .def("solve", &DenseQp::solve, nb::call_guard<nb::gil_scoped_release>(), "Solve from a cold start.")
      .def("get", &DenseQp::get, arg("field"), "A solution vector.")
      .def("info", &DenseQp::info, arg("field"), "status, iter or a residual of the last solve.");
}
