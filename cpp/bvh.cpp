// SOMA source kernels of datasets.soma: the BVH motion rows of read_bvh and slot_normals in numpy's order (fp.hpp).
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <locale.h>
#include <string>
#include <vector>

#include <nanobind/stl/string.h>

#include "bind.hpp"
#include "fp.hpp"

namespace {

// soma._unit of one 3-vector.
void unit(double x[3]) {
  double n = roto::fp::norm3_row(x);
  for (int i = 0; i < 3; i++) x[i] = x[i] / n;
}

// np.cross(a, b) of two 3-vectors.
void cross(const double *a, const double *b, double *c) {
  c[0] = a[1] * b[2] - a[2] * b[1];
  c[1] = a[2] * b[0] - a[0] * b[2];
  c[2] = a[0] * b[1] - a[1] * b[0];
}

// soma.slot_normals of posed vertices v (F, V, 3) -> (F, K, 3). Per face n (corners fv (N, 3), slot (N,)), the unit
// vector of face_frames(corners) @ m[n]; per slot, the unit sum of its faces' vectors, added from zero in face order.
roto::Out slot_normals(roto::Stack v, roto::Arr<int64_t, -1, 3> fv, roto::In<-1, 3> m, roto::Ints slot, size_t K) {
  using roto::fp::einsum_last;
  size_t F = v.shape(0), V = v.shape(1), N = fv.shape(0);
  if (v.shape(2) != 3 || m.shape(0) != N || slot.shape(0) != N) throw nb::value_error("slot_normals: shapes differ");
  roto::check_range(slot.data(), N, K, "slot_normals: slot out of range");
  roto::check_range(fv.data(), 3 * N, V, "slot_normals: vertex out of range");
  roto::Out out = roto::new_array({F, K, 3});
  std::fill_n(out.data(), F * K * 3, 0.0);
  for (size_t f = 0; f < F; f++) {
    const double *vf = v.data() + f * V * 3;
    double *of = out.data() + f * K * 3;
    for (size_t n = 0; n < N; n++) {
      const double *p0 = vf + 3 * fv.data()[3 * n], *p1 = vf + 3 * fv.data()[3 * n + 1],
                   *p2 = vf + 3 * fv.data()[3 * n + 2], *mn = m.data() + 3 * n;
      double d1[3], d2[3], e1[3], nrm[3], t[3], y[3];
      for (int i = 0; i < 3; i++) {
        d1[i] = p1[i] - p0[i];
        d2[i] = p2[i] - p0[i];
        e1[i] = d1[i];
      }
      unit(e1);
      cross(d1, d2, nrm);
      unit(nrm);
      cross(nrm, e1, t);
      for (int i = 0; i < 3; i++) y[i] = einsum_last(e1[i] * mn[0], t[i] * mn[1], nrm[i] * mn[2]);
      unit(y);
      double *o = of + 3 * slot.data()[n];
      for (int i = 0; i < 3; i++) o[i] = o[i] + y[i];
    }
    for (size_t k = 0; k < K; k++) unit(of + 3 * k);
  }
  return out;
}

bool space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }
bool numeric(char c) { return (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E'; }

// strtod of the "C" locale, whatever LC_NUMERIC the process holds.
double c_strtod(const char *s, char **stop) {
  static const locale_t c = newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(nullptr));
  return strtod_l(s, stop, c);
}

// The number lines of text as an (n, width) array of T, or None when a line holds another count of values or a token
// that is not a plain decimal number. strtod rounds each number to the nearest double; float32 rows then round to the
// nearest float.
template <class T>
nb::object rows_of(const std::string &text, size_t width) {
  std::vector<T> out;
  size_t rows = 0;
  const char *p = text.data(), *end = p + text.size();
  while (p < end) {
    const char *eol = static_cast<const char *>(std::memchr(p, '\n', end - p));
    if (!eol) eol = end;
    size_t count = 0;
    for (const char *q = p;;) {
      while (q < eol && space(*q)) q++;
      if (q == eol) break;
      const char *e = q;
      while (e < eol && !space(*e)) {
        if (!numeric(*e)) return nb::none();
        e++;
      }
      char *stop = nullptr;
      double v = c_strtod(q, &stop);      // stops at e or before: the character at e is white space or the final NUL
      if (stop != e) return nb::none();
      out.push_back(static_cast<T>(v));
      count++;
      q = e;
    }
    if (count && count != width) return nb::none();
    rows += count ? 1 : 0;
    p = eol + 1;
  }
  if (!width || !rows) return nb::none();
  return nb::cast(roto::to_array(out, {rows, width}));
}

}  // namespace

void bind_bvh(nb::module_ &m) {
  auto bvh_rows = [](const std::string &text, size_t width, bool float64) {
    return float64 ? rows_of<double>(text, width) : rows_of<float>(text, width);
  };
  m.def("bvh_rows", bvh_rows, nb::arg("text"), nb::arg("width"), nb::arg("float64"),
        "The motion rows of BVH text after its Frame Time line -> (rows, width) float64 or float32, or None when a "
        "line is not width plain decimal numbers.");
  m.def("slot_normals", &slot_normals, nb::arg("v"), nb::arg("face_vertices"), nb::arg("m"), nb::arg("face_slot"),
        nb::arg("slots"), "soma.slot_normals of posed vertices v (F, V, 3) -> (F, slots, 3).");
}
