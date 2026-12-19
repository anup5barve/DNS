#include "time/StableDt.hpp"

#include "operators/Operators.hpp"

#include <algorithm>
#include <cmath>

namespace dns {

namespace {

// Gershgorin bound of the 1-D Laplacian along one axis, over cell-centred rows
// (cells c) and staggered rows (faces f), ghost widths included at the walls.
real_t axisBound(const Axis& a) {
  real_t m = 0;
  for (int c = 0; c < a.n(); ++c)
    m = std::max(m, 2 * (1 / a.dxf(c) + 1 / a.dxf(c + 1)) / a.dx(c));
  for (int f = 0; f <= a.n(); ++f)
    m = std::max(m, 2 * (1 / a.dx(f - 1) + 1 / a.dx(f)) / a.dxf(f));
  return m;
}

} // namespace

real_t laplacianSpectralBound(const Grid& grid) {
  return axisBound(grid.x()) + axisBound(grid.y()) + axisBound(grid.z());
}

DtLimits stableDt(const Field& u, const Field& v, const Field& w, real_t nu,
                  const DtOptions& opt) {
  const Grid& grid = u.grid();
  detail::requireLoc(u, Loc::FaceX, grid, "stableDt");
  detail::requireLoc(v, Loc::FaceY, grid, "stableDt");
  detail::requireLoc(w, Loc::FaceZ, grid, "stableDt");

  const GridView g = grid.view();
  const ConstFieldView U = u.view(), V = v.view(), W = w.view();
  const real_t conv = parallel_max(grid.cells(), DNS_LAMBDA(int i, int j, int k) {
    return maxval(absval(U(i, j, k)), absval(U(i + 1, j, k))) / g.x.dx(i) +
           maxval(absval(V(i, j, k)), absval(V(i, j + 1, k))) / g.y.dx(j) +
           maxval(absval(W(i, j, k)), absval(W(i, j, k + 1))) / g.z.dx(k);
  });
  const real_t visc = nu * laplacianSpectralBound(grid);

  const real_t big = std::numeric_limits<real_t>::max();
  DtLimits lim;
  lim.convective = conv > 0 ? opt.cfl / conv : big;
  lim.viscous = visc > 0 ? opt.viscous / visc : big;
  lim.dt = std::min({lim.convective, lim.viscous, opt.dtMax});
  return lim;
}

} // namespace dns
