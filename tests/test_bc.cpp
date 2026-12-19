#include "bc/BoundaryConditions.hpp"
#include "fields/FieldRegistry.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

using namespace dns;

namespace {

const double kPi = 3.14159265358979323846;
const Loc kLocs[] = {Loc::Cell, Loc::FaceX, Loc::FaceY, Loc::FaceZ};

double tol(double scale) { return 256.0 * std::numeric_limits<real_t>::epsilon() * scale; }

Stretching tanhS(double beta) { return {StretchType::Tanh, Cluster::Both, beta, 1.0}; }
Stretching geomS(Cluster c, double r) { return {StretchType::Geometric, c, 2.0, r}; }

// Deterministic pseudo-random value of a point.
real_t hashValue(int i, int j, int k) {
  unsigned h = unsigned(i + 7) * 73856093u ^ unsigned(j + 7) * 19349663u ^ unsigned(k + 7) * 83492791u;
  return real_t((h % 10007u) / 10007.0 - 0.5);
}

// Sets every stored point to NaN, then the active points to phi(x, y, z): the
// BCs must fill everything else from the active points alone.
template <class F> void setActive(Field& f, F phi) {
  f.fill(std::numeric_limits<real_t>::quiet_NaN());
  const Range3 r = f.active();
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i)
        f(i, j, k) = real_t(phi(double(f.coord(0, i)), double(f.coord(1, j)), double(f.coord(2, k))));
}

// Max |f - phi| over all stored points (NaN counts as infinite error).
template <class F> double maxError(const Field& f, F phi) {
  const Range3 r = f.all();
  double err = 0;
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        const double e = std::abs(double(f(i, j, k)) -
                                  phi(double(f.coord(0, i)), double(f.coord(1, j)), double(f.coord(2, k))));
        if (!(e <= err)) err = std::isnan(e) ? std::numeric_limits<double>::infinity() : e;
      }
  return err;
}

} // namespace

// ---- Periodic --------------------------------------------------------------------

TEST(BC, PeriodicWrapsEveryLocation) {
  // Stretched periodic axes; n < ng in y and a single cell in z (2-D case).
  GridSpec gs;
  gs.x = {9, 0.0, 2.0, geomS(Cluster::Lower, 1.1), true};
  gs.y = {2, 0.0, 1.0, {}, true};
  gs.z = {1, 0.0, 0.1, {}, true};
  const Grid g(gs);
  const int n[3] = {g.nx(), g.ny(), g.nz()};
  auto wrap = [](int c, int m) { return ((c % m) + m) % m; };

  for (Loc loc : kLocs) {
    SCOPED_TRACE(toString(loc));
    Field f(g, "f", loc);
    f.fill(std::numeric_limits<real_t>::quiet_NaN());
    const Range3 a = f.active();
    for (int k = a.k0; k < a.k1; ++k)
      for (int j = a.j0; j < a.j1; ++j)
        for (int i = a.i0; i < a.i1; ++i) f(i, j, k) = hashValue(i, j, k);
    f.fillGhosts();

    const Range3 r = f.all();
    for (int k = r.k0; k < r.k1; ++k)
      for (int j = r.j0; j < r.j1; ++j)
        for (int i = r.i0; i < r.i1; ++i)
          ASSERT_EQ(f(i, j, k), hashValue(wrap(i, n[0]), wrap(j, n[1]), wrap(k, n[2])))
              << i << "," << j << "," << k;
  }
}

// ---- Dirichlet / Neumann: exact for fields linear in the wall direction ----------

TEST(BC, DirichletNeumannExactForLinearOnStretchedGrid) {
  const double a0 = 0.7, b = -1.3;
  for (int d = 0; d < 3; ++d)
    for (BCType type : {BCType::Dirichlet, BCType::Neumann}) {
      // Wall direction d is stretched; the others are periodic (also exercises edges).
      GridSpec gs;
      gs.x = {6, 0.0, 1.5, {}, true};
      gs.y = {5, -1.0, 1.0, geomS(Cluster::Upper, 1.15), true};
      gs.z = {4, 0.0, 1.0, {}, true};
      AxisSpec& w = d == 0 ? gs.x : d == 1 ? gs.y : gs.z;
      w = {7, -0.5, 1.5, tanhS(2.5), false};
      const Grid g(gs);
      const Axis& ax = g.axis(d);

      auto phi = [&](double x, double y, double z) {
        const double xd = d == 0 ? x : d == 1 ? y : z;
        return a0 + b * xd;
      };
      for (Loc loc : kLocs) {
        SCOPED_TRACE(std::string(toString(loc)) + " " + toString(type) + " wall dir " +
                     std::to_string(d));
        Field f(g, "f", loc);
        if (type == BCType::Dirichlet) {
          f.setBC(d, Side::Lo, BC::dirichlet(real_t(a0 + b * ax.x0())));
          f.setBC(d, Side::Hi, BC::dirichlet(real_t(a0 + b * ax.x1())));
        } else {
          f.setBC(d, BC::neumann(real_t(b)));
        }
        setActive(f, phi);
        f.fillGhosts();
        EXPECT_LT(maxError(f, phi), tol(4.0));
      }
    }
}

TEST(BC, NeumannAllWallsExactForLinearIncludingCorners) {
  const double c0 = 0.2, cx = 1.1, cy = -0.6, cz = 2.3;
  GridSpec gs;
  gs.x = {5, 0.0, 2.0, geomS(Cluster::Lower, 1.2), false};
  gs.y = {6, -1.0, 1.0, tanhS(2.0), false};
  gs.z = {3, 0.0, 0.5, geomS(Cluster::Both, 1.3), false};
  const Grid g(gs);
  auto phi = [&](double x, double y, double z) { return c0 + cx * x + cy * y + cz * z; };
  const double grad[3] = {cx, cy, cz};

  for (Loc loc : kLocs) {
    SCOPED_TRACE(toString(loc));
    Field f(g, "f", loc);
    for (int d = 0; d < 3; ++d) f.setBC(d, BC::neumann(real_t(grad[d])));
    setActive(f, phi);
    f.fillGhosts();
    EXPECT_LT(maxError(f, phi), tol(8.0));
  }
}

TEST(BC, ChannelMixedPeriodicAndWall) {
  // x, z periodic (stretched x), y walls: smooth periodic in x, z plus linear in y.
  GridSpec gs;
  gs.x = {8, 0.0, 2.0 * kPi, geomS(Cluster::Both, 1.1), true};
  gs.y = {9, -1.0, 1.0, tanhS(2.2), false};
  gs.z = {6, 0.0, kPi, {}, true};
  const Grid g(gs);
  const double b = 0.8;
  auto phi = [&](double x, double y, double z) { return std::sin(x) * std::cos(2 * z) + b * y; };

  for (Loc loc : kLocs) {
    SCOPED_TRACE(toString(loc));
    Field f(g, "f", loc);
    f.setBC(1, BC::neumann(real_t(b)));
    setActive(f, phi);
    f.fillGhosts();
    EXPECT_LT(maxError(f, phi), tol(8.0));
  }
}

TEST(BC, DirichletValueAtBoundary) {
  GridSpec gs;
  gs.x = {4, 0.0, 1.0, {}, true};
  gs.y = {10, 0.0, 1.0, geomS(Cluster::Lower, 1.2), false};
  gs.z = {1, 0.0, 1.0, {}, true};
  const Grid g(gs);
  const real_t gLo = real_t(0.25), gHi = real_t(-2.0);
  const int ny = g.ny();

  Field c(g, "c", Loc::Cell), v(g, "v", Loc::FaceY);
  for (Field* f : {&c, &v}) {
    f->setBC(1, Side::Lo, BC::dirichlet(gLo));
    f->setBC(1, Side::Hi, BC::dirichlet(gHi));
    setActive(*f, [](double x, double y, double) { return std::cos(3 * x) * std::exp(y); });
    f->fillGhosts();
  }
  double errC = 0, errV = 0;
  for (int i = 0; i < g.nx(); ++i) {
    // cell-centred: mean of the two cells straddling the wall (equidistant from it)
    errC = std::max(errC, std::abs(double(0.5 * (c(i, -1, 0) + c(i, 0, 0)) - gLo)));
    errC = std::max(errC, std::abs(double(0.5 * (c(i, ny - 1, 0) + c(i, ny, 0)) - gHi)));
    // staggered: the boundary face itself, ghosts odd about it
    errV = std::max(errV, std::abs(double(v(i, 0, 0) - gLo)) + std::abs(double(v(i, ny, 0) - gHi)));
    for (int m = 1; m <= g.ng(); ++m) {
      errV = std::max(errV, std::abs(double(v(i, -m, 0) + v(i, m, 0) - 2 * gLo)));
      errV = std::max(errV, std::abs(double(v(i, ny + m, 0) + v(i, ny - m, 0) - 2 * gHi)));
    }
  }
  EXPECT_LT(errC, tol(4.0));
  EXPECT_LT(errV, tol(4.0));
}

TEST(BC, ZeroNeumannMirrors) {
  GridSpec gs;
  gs.x = {7, 0.0, 1.0, tanhS(1.5), false};
  gs.y = {1, 0.0, 1.0, {}, true};
  gs.z = {1, 0.0, 1.0, {}, true};
  const Grid g(gs);
  const int n = g.nx();
  Field c(g, "c", Loc::Cell), u(g, "u", Loc::FaceX);
  c.setBC(0, BC::neumann(0));
  u.setBC(0, BC::neumann(0));
  setActive(c, [](double x, double, double) { return std::sin(5 * x); });
  setActive(u, [](double x, double, double) { return std::sin(5 * x); });
  c.fillGhosts();
  u.fillGhosts();
  for (int m = 0; m < g.ng(); ++m) {
    EXPECT_EQ(c(-1 - m, 0, 0), c(m, 0, 0));
    EXPECT_EQ(c(n + m, 0, 0), c(n - 1 - m, 0, 0));
  }
  EXPECT_EQ(u(0, 0, 0), u(1, 0, 0));
  EXPECT_EQ(u(n, 0, 0), u(n - 1, 0, 0));
  for (int m = 1; m <= g.ng(); ++m) {
    EXPECT_EQ(u(-m, 0, 0), u(m, 0, 0));
    EXPECT_EQ(u(n + m, 0, 0), u(n - m, 0, 0));
  }
}

// ---- No-slip walls -----------------------------------------------------------------

TEST(BC, NoSlipChannelWithMovingTopWall) {
  GridSpec gs;
  gs.x = {8, 0.0, 4.0, {}, true};
  gs.y = {12, -1.0, 1.0, tanhS(2.5), false};
  gs.z = {4, 0.0, 2.0, {}, true};
  const Grid g(gs);
  FieldRegistry reg(g);
  reg.addVelocity();
  Field &u = reg.get("u"), &v = reg.get("v"), &w = reg.get("w");
  const real_t uTop = real_t(1.5), wTop = real_t(-0.5);
  setNoSlipWall(u, v, w, 1, Side::Lo);
  setNoSlipWall(u, v, w, 1, Side::Hi, {uTop, real_t(7), wTop}); // normal part ignored
  EXPECT_EQ(v.bc()(1, Side::Hi).value, real_t(0));

  for (Field* f : {&u, &v, &w})
    setActive(*f, [](double x, double y, double z) { return 1 + std::sin(x + 2 * y) * std::cos(z); });
  reg.fillGhosts();

  const int ny = g.ny(), ng = g.ng();
  double errT = 0, errN = 0;
  for (int k = -ng; k < g.nz() + ng; ++k)
    for (int i = -ng; i < g.nx() + ng; ++i) {
      // tangential: wall velocity at the wall, interpolated from straddling cells
      errT = std::max(errT, std::abs(double(0.5 * (u(i, -1, k) + u(i, 0, k)))));
      errT = std::max(errT, std::abs(double(0.5 * (u(i, ny - 1, k) + u(i, ny, k)) - uTop)));
      errT = std::max(errT, std::abs(double(0.5 * (w(i, -1, k) + w(i, 0, k)))));
      errT = std::max(errT, std::abs(double(0.5 * (w(i, ny - 1, k) + w(i, ny, k)) - wTop)));
      // normal: zero on the wall, odd ghosts
      errN = std::max(errN, std::abs(double(v(i, 0, k))) + std::abs(double(v(i, ny, k))));
      for (int m = 1; m <= ng; ++m)
        errN = std::max(errN, std::abs(double(v(i, -m, k) + v(i, m, k))) +
                                  std::abs(double(v(i, ny + m, k) + v(i, ny - m, k))));
    }
  EXPECT_LT(errT, tol(4.0));
  EXPECT_EQ(errN, 0.0);
}

// ---- Validation ----------------------------------------------------------------------

TEST(BC, ValidationErrors) {
  GridSpec gs;
  gs.x = {8, 0.0, 1.0, {}, true};
  gs.y = {8, 0.0, 1.0, {}, false};
  gs.z = {2, 0.0, 1.0, {}, false}; // fewer cells than ghost layers
  const Grid g(gs);

  Field p(g, "p", Loc::Cell);
  EXPECT_THROW(p.fillGhosts(), std::invalid_argument); // unset
  p.setBC(1, BC::neumann(0));
  p.setBC(2, BC::neumann(0));
  EXPECT_THROW(p.fillGhosts(), std::invalid_argument); // nz < ng

  GridSpec gs2 = gs;
  gs2.z = {8, 0.0, 1.0, {}, false};
  const Grid g2(gs2);
  Field q(g2, "q", Loc::Cell);
  q.setBC(1, BC::neumann(0));
  q.setBC(2, BC::dirichlet(1));
  EXPECT_NO_THROW(q.fillGhosts());
  q.setBC(1, Side::Hi, BC::periodic()); // periodic on a wall axis
  EXPECT_THROW(q.fillGhosts(), std::invalid_argument);
  q.setBC(1, Side::Hi, BC::neumann(0));
  q.setBC(0, Side::Lo, BC::dirichlet(0)); // wall BC on a periodic axis
  EXPECT_THROW(q.fillGhosts(), std::invalid_argument);
  q.setBC(0, Side::Lo, BC::periodic());
  q.setBC(2, Side::Lo, BC::noSlip()); // noslip on a scalar
  EXPECT_THROW(q.fillGhosts(), std::invalid_argument);

  Field u(g2, "u", Loc::FaceX), v(g2, "v", Loc::FaceY);
  EXPECT_THROW(setNoSlipWall(v, u, u, 1, Side::Lo), std::invalid_argument);
}

TEST(BC, TypeNames) {
  for (BCType t : {BCType::Periodic, BCType::Dirichlet, BCType::Neumann, BCType::NoSlip})
    EXPECT_EQ(bcTypeFromString(toString(t)), t);
  EXPECT_EQ(bcTypeFromString("No-Slip"), BCType::NoSlip);
  EXPECT_THROW(bcTypeFromString("robin"), std::invalid_argument);
}
