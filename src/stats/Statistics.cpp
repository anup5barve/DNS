#include "stats/Statistics.hpp"

#include "operators/Operators.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dns {

namespace {

// Control volume of point (i,j,k) of a field staggered by (sx, sy, sz).
DNS_INLINE real_t controlVolume(const GridView& g, int sx, int sy, int sz, int i, int j, int k) {
  return (sx ? g.x.dxf(i) : g.x.dx(i)) * (sy ? g.y.dxf(j) : g.y.dx(j)) *
         (sz ? g.z.dxf(k) : g.z.dx(k));
}

} // namespace

real_t rmsCells(const Field& f) {
  detail::requireLoc(f, Loc::Cell, f.grid(), "rmsCells");
  const Grid& grid = f.grid();
  const GridView g = grid.view();
  const ConstFieldView F = f.view();
  const real_t s = parallel_sum(grid.cells(), DNS_LAMBDA(int i, int j, int k) {
    return g.vol(i, j, k) * F(i, j, k) * F(i, j, k);
  });
  return std::sqrt(s / real_t(grid.volume()));
}

Statistics::Statistics(const Grid& /*grid*/) {}

real_t meanSquareHalf(const Field& f) {
  const GridView g = f.grid().view();
  const ConstFieldView F = f.view();
  const int sx = f.stag(0), sy = f.stag(1), sz = f.stag(2);
  const real_t s = parallel_sum(f.active(), DNS_LAMBDA(int i, int j, int k) {
    return controlVolume(g, sx, sy, sz, i, j, k) * F(i, j, k) * F(i, j, k);
  });
  return real_t(0.5) * s / real_t(f.grid().volume());
}

GlobalStats Statistics::compute(const Field& u, const Field& v, const Field& w, real_t nu) {
  const Field* vel[3] = {&u, &v, &w};
  const Grid& grid = u.grid();
  const GridView g = grid.view();
  const real_t V = real_t(grid.volume());

  GlobalStats s;
  for (int d = 0; d < 3; ++d) {
    const Field& f = *vel[d];
    detail::requireLoc(f, Loc(int(Loc::FaceX) + d), grid, "Statistics");
    s.kineticEnergy += meanSquareHalf(f);

    const ConstFieldView F = f.view();
    s.maxVelocity = std::max(s.maxVelocity, parallel_max(f.active(), DNS_LAMBDA(int i, int j, int k) {
      return absval(F(i, j, k));
    }));

    if (nu != 0) {
      Field lap(grid, "stats_lap", f.loc());
      laplacian(f, lap);
      const ConstFieldView L = static_cast<const Field&>(lap).view();
      const int sx = f.stag(0), sy = f.stag(1), sz = f.stag(2);
      s.dissipation -= nu / V * parallel_sum(f.active(), DNS_LAMBDA(int i, int j, int k) {
        return controlVolume(g, sx, sy, sz, i, j, k) * F(i, j, k) * L(i, j, k);
      });
    }
  }
  Field div(grid, "stats_div", Loc::Cell);
  divergence(u, v, w, div);
  s.divergence = rmsCells(div);
  return s;
}

namespace {

// sum dV e^2 and max |e| over the active points, e = f - other(d, x).
template <class E> void accumulate(const Field& f, E err, double& sum, double& mx) {
  const Range3 r = f.active();
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        const int c[3] = {i, j, k};
        double dV = 1;
        for (int e = 0; e < 3; ++e)
          dV *= f.stag(e) ? f.grid().axis(e).dxf(c[e]) : f.grid().axis(e).dx(c[e]);
        const double e = err(i, j, k);
        sum += dV * e * e;
        if (!(std::abs(e) <= mx)) mx = std::isnan(e) ? INFINITY : std::abs(e);
      }
}

} // namespace

VelocityErrors velocityErrors(const Field* const vel[3], const VelocityFn& exact) {
  double sum = 0;
  VelocityErrors e;
  for (int d = 0; d < 3; ++d) {
    const Field& f = *vel[d];
    accumulate(f, [&](int i, int j, int k) {
      const double x[3] = {f.coord(0, i), f.coord(1, j), f.coord(2, k)};
      return double(f(i, j, k)) - exact(d, x);
    }, sum, e.max);
  }
  e.l2 = std::sqrt(sum / vel[0]->grid().volume());
  return e;
}

VelocityErrors velocityDifference(const Field* const a[3], const Field* const b[3]) {
  double sum = 0;
  VelocityErrors e;
  for (int d = 0; d < 3; ++d) {
    const Field &fa = *a[d], &fb = *b[d];
    accumulate(fa, [&](int i, int j, int k) { return double(fa(i, j, k)) - fb(i, j, k); }, sum, e.max);
  }
  e.l2 = std::sqrt(sum / a[0]->grid().volume());
  return e;
}

} // namespace dns

namespace dns {

namespace {

// Bracketing points c, c+1 of f along d around coordinate X and the weight of
// c+1, searched over the stored range (ghosts included).
void bracket(const Field& f, int d, double X, int& c, double& w) {
  const int lo = -f.ng(), hi = f.n(d) + f.ng() - 1;
  if (X < f.coord(d, lo) || X > f.coord(d, hi))
    throw std::invalid_argument("lineProfile: point outside the domain");
  c = lo;
  while (c + 1 < hi && double(f.coord(d, c + 1)) <= X) ++c;
  const double x0 = f.coord(d, c), x1 = f.coord(d, c + 1);
  w = (X - x0) / (x1 - x0);
}

} // namespace

LineProfile lineProfile(const Field& f, int axis, const double point[3]) {
  if (axis < 0 || axis > 2) throw std::invalid_argument("lineProfile: axis must be 0, 1 or 2");
  const int a = (axis + 1) % 3, b = (axis + 2) % 3;
  int ca, cb;
  double wa, wb;
  bracket(f, a, point[a], ca, wa);
  bracket(f, b, point[b], cb, wb);

  // f at index m along `axis`, bilinear across.
  const auto at = [&](int m) {
    double s = 0;
    for (int ia = 0; ia < 2; ++ia)
      for (int ib = 0; ib < 2; ++ib) {
        const double w = (ia ? wa : 1 - wa) * (ib ? wb : 1 - wb);
        if (w == 0) continue;
        int idx[3];
        idx[axis] = m;
        idx[a] = ca + ia;
        idx[b] = cb + ib;
        s += w * double(f(idx[0], idx[1], idx[2]));
      }
    return s;
  };

  const Axis& ax = f.grid().axis(axis);
  const bool wall = !ax.periodic();
  const bool stag = f.stag(axis) != 0;
  // Staggered + periodic: face n duplicates face 0 and is left out.
  const int count = stag && !wall ? f.n(axis) - 1 : f.n(axis);
  LineProfile p;
  if (wall && !stag) {
    p.coord.push_back(ax.xf(0));
    p.value.push_back(0.5 * (at(-1) + at(0)));
  }
  for (int m = 0; m < count; ++m) {
    p.coord.push_back(f.coord(axis, m));
    p.value.push_back(at(m));
  }
  if (wall && !stag) {
    const int n = ax.n();
    p.coord.push_back(ax.xf(n));
    p.value.push_back(0.5 * (at(n - 1) + at(n)));
  }
  return p;
}

} // namespace dns
