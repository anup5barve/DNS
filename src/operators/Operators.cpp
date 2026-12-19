#include "operators/Operators.hpp"

#include <stdexcept>
#include <string>

namespace dns {

namespace detail {

void requireLoc(const Field& f, Loc loc, const Grid& grid, const char* op) {
  if (f.loc() != loc)
    throw std::invalid_argument(std::string(op) + ": field '" + f.name() + "' is on " +
                                toString(f.loc()) + ", expected " + toString(loc));
  if (&f.grid() != &grid)
    throw std::invalid_argument(std::string(op) + ": field '" + f.name() + "' is on another grid");
}

void requireDistinct(const Field& in, const Field& out, const char* op) {
  if (&in == &out)
    throw std::invalid_argument(std::string(op) + ": input '" + in.name() +
                                "' cannot also be the output");
}

} // namespace detail

using detail::store;

void divergence(const Field& u, const Field& v, const Field& w, Field& out, real_t scale,
                Assign mode) {
  const Grid& grid = out.grid();
  detail::requireLoc(u, Loc::FaceX, grid, "divergence");
  detail::requireLoc(v, Loc::FaceY, grid, "divergence");
  detail::requireLoc(w, Loc::FaceZ, grid, "divergence");
  detail::requireLoc(out, Loc::Cell, grid, "divergence");

  const GridView g = grid.view();
  const ConstFieldView U = u.view(), V = v.view(), W = w.view();
  const FieldView o = out.view();
  const bool add = mode == Assign::Add;
  parallel_for(out.active(), DNS_LAMBDA(int i, int j, int k) {
    const real_t div = (U(i + 1, j, k) - U(i, j, k)) / g.x.dx(i) +
                       (V(i, j + 1, k) - V(i, j, k)) / g.y.dx(j) +
                       (W(i, j, k + 1) - W(i, j, k)) / g.z.dx(k);
    store(o(i, j, k), scale * div, add);
  });
}

void gradient(const Field& p, int d, Field& out, real_t scale, Assign mode) {
  if (d < 0 || d > 2) throw std::invalid_argument("gradient: direction must be 0, 1 or 2");
  const Grid& grid = out.grid();
  detail::requireLoc(p, Loc::Cell, grid, "gradient");
  detail::requireLoc(out, Loc(int(Loc::FaceX) + d), grid, "gradient");

  const AxisView a = grid.view().axis(d);
  const ConstFieldView P = p.view();
  const idx_t s = P.stride(d);
  const FieldView o = out.view();
  const bool add = mode == Assign::Add;
  // Face f along d sits between cells f-1 and f, which share its index.
  parallel_for(out.active(), DNS_LAMBDA(int i, int j, int k) {
    const int f = d == 0 ? i : d == 1 ? j : k;
    const real_t* q = &P(i, j, k);
    store(o(i, j, k), scale * (q[0] - q[-s]) / a.dxf(f), add);
  });
}

void laplacian(const Field& phi, Field& out, real_t scale, Assign mode) {
  detail::requireLoc(out, phi.loc(), phi.grid(), "laplacian");
  detail::requireDistinct(phi, out, "laplacian");

  const GridView g = phi.grid().view();
  const ConstFieldView Q = phi.view();
  const int st[3] = {phi.stag(0), phi.stag(1), phi.stag(2)};
  const FieldView o = out.view();
  const bool add = mode == Assign::Add;
  parallel_for(out.active(), DNS_LAMBDA(int i, int j, int k) {
    const int p[3] = {i, j, k};
    const real_t* q = &Q(i, j, k);
    real_t sum = 0;
    for (int d = 0; d < 3; ++d) {
      const AxisView a = g.axis(d);
      const idx_t s = Q.stride(d);
      const int c = p[d];
      const real_t up = q[s] - q[0], dn = q[0] - q[-s];
      sum += st[d] ? (up / a.dx(c) - dn / a.dx(c - 1)) / a.dxf(c)
                   : (up / a.dxf(c + 1) - dn / a.dxf(c)) / a.dx(c);
    }
    store(o(i, j, k), scale * sum, add);
  });
}

} // namespace dns
