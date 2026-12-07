// Signed distance of points to one convex hull (hull.Hull.signed_distance): the face planes, then for each point
// outside the nearest surface point on the faces that the plane and ball bounds keep. Arithmetic follows numpy's
// order (fp.hpp).
#include <cmath>
#include <optional>
#include <vector>

#include <nanobind/stl/optional.h>

#include "bind.hpp"
#include "fp.hpp"

namespace {

using roto::In, roto::fp::dot3_row;

// hull.closest_on_triangles for one point p and triangle (a, b, c): Voronoi regions tested in the order of the
// np.where cascade, a later region winning.
void closest(const double *p, const double *a, const double *b, const double *c, double *out) {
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

double gap(const double *p, const double *q) {   // np.linalg.norm(q - p, axis=1) of one row
  const double d[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]};
  return roto::fp::norm3_row(d);
}

// hull.Hull.signed_distance of points x (n, 3) -> (dist (n,), normal (n, 3)); a point whose largest plane value is
// at least far keeps that value. prune_tol: slack of the face bounds; nrm (F, 3), off (F,), tri (F, 3, 3): face
// normals, offsets and triangles; centre (F, 3), radius (F,): the ball of each triangle. planes (n, F) =
// x @ nrm.T + off and xc (n, F) = x @ centre.T, when given (numpy's products for one point), replace the products of
// matmul3, which follows numpy's dgemm order for two or more points.
nb::tuple hull_signed_distance(In<-1, 3> x, double far, double prune_tol, In<-1, 3> nrm, In<-1> off,
                               In<-1, 3, 3> tri, In<-1, 3> centre, In<-1> radius, std::optional<In<-1, -1>> planes_in,
                               std::optional<In<-1, -1>> xc_in) {
  size_t n = x.shape(0), F = nrm.shape(0);
  if (!F || off.shape(0) != F || tri.shape(0) != F || centre.shape(0) != F || radius.shape(0) != F)
    throw nb::value_error("hull_signed_distance: the face arrays differ in length");
  if (planes_in.has_value() != xc_in.has_value() ||
      (planes_in && (planes_in->shape(0) != n || planes_in->shape(1) != F || xc_in->shape(0) != n ||
                     xc_in->shape(1) != F)))
    throw nb::value_error("hull_signed_distance: planes and xc are (n, F), both or neither");
  roto::Out dist = roto::new_array({n}), normal = roto::new_array({n, 3});
  const double *N = nrm.data(), *T = tri.data(), *C = centre.data(), *R = radius.data();
  std::vector<double> planes(F);
  for (size_t i = 0; i < n; i++) {
    const double *p = x.data() + 3 * i;
    size_t k = 0;
    for (size_t f = 0; f < F; f++) {   // x @ nrm.T + off, then the first largest
      planes[f] = planes_in ? planes_in->data()[i * F + f] : roto::fp::matmul3(p, N + 3 * f, 1) + off.data()[f];
      if (planes[f] > planes[k] || (std::isnan(planes[f]) && !std::isnan(planes[k]))) k = f;
    }
    double d = planes[k], *nout = normal.data() + 3 * i;
    for (int a = 0; a < 3; a++) nout[a] = N[3 * k + a];
    if (d > 0.0 && d < far) {   // the faces within the distance to face k (plane and ball bounds)
      double cp[3], best[3];
      closest(p, T + 9 * k, T + 9 * k + 3, T + 9 * k + 6, cp);
      double lim = gap(p, cp) + prune_tol, xx = dot3_row(p, p), dmin = INFINITY;
      for (size_t f = 0; f < F; f++) {
        double xc = xc_in ? xc_in->data()[i * F + f] : roto::fp::matmul3(p, C + 3 * f, 1);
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
    }
    dist.data()[i] = d;
  }
  return nb::make_tuple(dist, normal);
}

}  // namespace

void bind_pieces(nb::module_ &m) {
  using nb::arg;
  m.def("hull_signed_distance", &hull_signed_distance, arg("x"), arg("far"), arg("prune_tol"), arg("nrm"), arg("off"),
        arg("tri"), arg("centre"), arg("radius"), arg("planes").none(), arg("xc").none(),
        "hull.Hull.signed_distance -> (dist (n,), normal (n, 3)).");
}
