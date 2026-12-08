// Signed distance of points to one convex hull (hull.Hull.signed_distance): the face planes, then for each point
// outside the nearest surface point on the faces that the plane and ball bounds keep. Arithmetic follows numpy's
// order (fp.hpp).
#include <cmath>
#include <optional>
#include <vector>

#include <nanobind/stl/optional.h>

#include "bind.hpp"
#include "hull.hpp"

namespace {

using roto::In, roto::fp::dot3_row;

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
  std::vector<double> planes(F);
  for (size_t i = 0; i < n; i++)
    dist.data()[i] = roto::hull_distance(x.data() + 3 * i, F, nrm.data(), off.data(), tri.data(), centre.data(),
                                         radius.data(), far, prune_tol, planes.data(), normal.data() + 3 * i,
                                         planes_in ? planes_in->data() + i * F : nullptr,
                                         xc_in ? xc_in->data() + i * F : nullptr);
  return nb::make_tuple(dist, normal);
}

}  // namespace

void bind_pieces(nb::module_ &m) {
  using nb::arg;
  m.def("hull_signed_distance", &hull_signed_distance, arg("x"), arg("far"), arg("prune_tol"), arg("nrm"), arg("off"),
        arg("tri"), arg("centre"), arg("radius"), arg("planes").none(), arg("xc").none(),
        "hull.Hull.signed_distance -> (dist (n,), normal (n, 3)).");
}
