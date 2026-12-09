// The least-norm translation that holds a set of half-spaces (Solver.restore_ground).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace roto {

// Solver.restore_ground: the least-norm translation d (3,) with G_i . d >= b_i for every row i of (g (n, 3), b (n)),
// by the dual active-set method of D. Goldfarb and A. Idnani (Math. Programming 27, 1983) for the Hessian I. From
// d = 0 the most violated row (by more than 1e-12) joins the active set, after the active rows whose multipliers the
// move would turn negative leave it, until every row holds. x <- d -> conflict: conflict is empty when every row holds;
// otherwise the rows that no d holds together (the joining row and the active rows that oppose it), d the last iterate.
inline std::vector<int64_t> least_norm(const double *g, const double *b, size_t n, double *x) {
  x[0] = x[1] = x[2] = 0.0;
  auto dot = [](const double *u, const double *v) { return (u[0] * v[0] + u[1] * v[1]) + u[2] * v[2]; };
  auto slack = [&](size_t i) { return dot(g + 3 * i, x) - b[i]; };
  std::vector<size_t> act;   // active rows, at most 3 with independent normals
  std::vector<double> lam;   // their multipliers
  std::vector<int64_t> conflict;
  for (size_t it = 0;; it++) {
    if (it > 10 * n + 10) throw std::runtime_error("least_norm: the active set cycles");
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
        return conflict;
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
  return conflict;
}

}  // namespace roto
