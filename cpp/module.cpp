// roto._core. Each source file binds its own names (bind.hpp).
#include "bind.hpp"

NB_MODULE(_core, m) {
  bind_pairs(m);
  bind_frame(m);
  bind_ocp(m);
  bind_pieces(m);
  bind_bvh(m);
}
