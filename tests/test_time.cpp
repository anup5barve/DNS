#include "Mms.hpp"
#include "operators/Operators.hpp"
#include "time/StableDt.hpp"
#include "time/TimeIntegrator.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace dns;
using namespace dns::test;

namespace time_test {
// Named (not anonymous): its functions and structs enclose CUDA lambdas.

const TimeScheme kSchemes[] = {TimeScheme::RK2, TimeScheme::RK3};

int order(TimeScheme s) { return s == TimeScheme::RK2 ? 2 : 3; }

GridSpec periodicBox(int nx, int ny, int nz) {
  GridSpec gs;
  gs.x = {nx, 0.0, 1.0, {}, true};
  gs.y = {ny, 0.0, 1.0, {}, true};
  gs.z = {nz, 0.0, 1.0, {}, true};
  return gs;
}

// Coupled, nonlinear, non-autonomous ODE per cell, manufactured so that
//   a = s (1 + sin(t)/2),  b = 1 + 0.3 s cos(t),  s = 1 + 0.1 (i + 2 j):
//   a' = -a b + ga(t),  b' = a^2 - b + gb(t).
// Exercises the stage times C_k, the order conditions beyond the linear ones,
// and that every component of F reads the state from before the update.
struct ManufacturedOde final : RkSystem {
  Field a, b;
  explicit ManufacturedOde(const Grid& g) : a(g, "a", Loc::Cell), b(g, "b", Loc::Cell) {}

  static double scale(int i, int j) { return 1 + 0.1 * (i + 2 * j); }
  static double exactA(double s, double t) { return s * (1 + 0.5 * std::sin(t)); }
  static double exactB(double s, double t) { return 1 + 0.3 * s * std::cos(t); }

  void setExact(double t) {
    const Range3 r = a.active();
    for (int k = r.k0; k < r.k1; ++k)
      for (int j = r.j0; j < r.j1; ++j)
        for (int i = r.i0; i < r.i1; ++i) {
          a(i, j, k) = real_t(exactA(scale(i, j), t));
          b(i, j, k) = real_t(exactB(scale(i, j), t));
        }
    a.fillGhosts();
    b.fillGhosts();
  }

  double maxError(double t) const {
    const Range3 r = a.active();
    double e = 0;
    for (int k = r.k0; k < r.k1; ++k)
      for (int j = r.j0; j < r.j1; ++j)
        for (int i = r.i0; i < r.i1; ++i) {
          const double s = scale(i, j);
          e = std::max(e, std::abs(a(i, j, k) - exactA(s, t)));
          e = std::max(e, std::abs(b(i, j, k) - exactB(s, t)));
        }
    return e;
  }

  std::vector<Field*> state() override { return {&a, &b}; }

  void addRhs(real_t t, const std::vector<Field*>& out, real_t scl) override {
    const FieldView A = a.view(), B = b.view();
    const FieldView QA = out[0]->view(), QB = out[1]->view();
    const double tt = t;
    parallel_for(a.active(), DNS_LAMBDA(int i, int j, int k) {
      const double s = 1 + 0.1 * (i + 2 * j);
      const double ae = s * (1 + 0.5 * std::sin(tt)), be = 1 + 0.3 * s * std::cos(tt);
      const double ga = 0.5 * s * std::cos(tt) + ae * be;
      const double gb = -0.3 * s * std::sin(tt) - ae * ae + be;
      const double av = A(i, j, k), bv = B(i, j, k);
      QA(i, j, k) += scl * real_t(-av * bv + ga);
      QB(i, j, k) += scl * real_t(av * av - bv + gb);
    });
  }
};

// Max error at t = 1 after n steps of size 1/n, from t0 = 0.3.
double odeError(TimeScheme s, int n) {
  const Grid g(periodicBox(4, 3, 1));
  ManufacturedOde ode(g);
  const double t0 = 0.3, T = 1.0;
  ode.setExact(t0);
  TimeIntegrator rk(s);
  const real_t dt = real_t(T / n);
  for (int m = 0; m < n; ++m) rk.step(ode, real_t(t0 + m * (T / n)), dt);
  return ode.maxError(t0 + T);
}

// du/dt = lambda u, lambda < 0, one cell.
struct LinearDecay final : RkSystem {
  Field u;
  real_t lambda;
  LinearDecay(const Grid& g, real_t lam) : u(g, "u", Loc::Cell), lambda(lam) {}
  std::vector<Field*> state() override { return {&u}; }
  void addRhs(real_t, const std::vector<Field*>& out, real_t scl) override {
    const FieldView U = u.view();
    const FieldView Q = out[0]->view();
    const real_t c = scl * lambda;
    parallel_for(u.active(), DNS_LAMBDA(int i, int j, int k) { Q(i, j, k) += c * U(i, j, k); });
  }
};

// phi' = nu lap(phi), homogeneous Dirichlet walls.
struct Heat final : RkSystem {
  Field phi;
  real_t nu;
  Heat(const Grid& g, real_t n) : phi(g, "phi", Loc::Cell), nu(n) {
    for (int d = 0; d < 3; ++d)
      if (!g.axis(d).periodic()) phi.setBC(d, BC::dirichlet(0));
  }
  std::vector<Field*> state() override { return {&phi}; }
  void addRhs(real_t, const std::vector<Field*>& out, real_t scl) override {
    laplacian(phi, *out[0], nu * scl, Assign::Add);
  }
};

double maxAbs(const Field& f) {
  const ConstFieldView F = f.view();
  return parallel_max(f.active(), DNS_LAMBDA(int i, int j, int k) { return absval(F(i, j, k)); });
}

} // namespace time_test

using namespace time_test;

TEST(TimeScheme, Names) {
  EXPECT_EQ(timeSchemeFromString("RK3"), TimeScheme::RK3);
  EXPECT_STREQ(toString(TimeScheme::RK2), "rk2");
  EXPECT_THROW(timeSchemeFromString("euler"), std::invalid_argument);
  EXPECT_EQ(TimeIntegrator(TimeScheme::RK2).stages(), 2);
  EXPECT_EQ(TimeIntegrator(TimeScheme::RK3).stages(), 3);
}

TEST(TimeIntegrator, OrderOnNonlinearOde) {
  // Steps 8..64; single precision: 4..32 with the order from the coarser pair,
  // since the finest RK3 error (~4e-6) is at round-off.
  const int n0 = sizeof(real_t) == 8 ? 8 : 4, last = sizeof(real_t) == 8 ? 3 : 2;
  for (TimeScheme s : kSchemes) {
    std::vector<double> e;
    for (int l = 0; l < 4; ++l) e.push_back(odeError(s, n0 << l));
    const double p = std::log2(e[last - 1] / e[last]);
    std::printf("  %s: err %.2e %.2e %.2e %.2e  order %.2f\n", toString(s), e[0], e[1], e[2],
                e[3], p);
    EXPECT_NEAR(p, order(s), 0.15) << toString(s);
  }
}

TEST(TimeIntegrator, RealAxisStabilityBoundary) {
  // |R(z)| <= 1 just inside realStability, > 1 just outside.
  const Grid g(periodicBox(1, 1, 1));
  for (TimeScheme s : kSchemes) {
    const real_t zmax = dispatchTimeScheme(s, [](auto sch) { return decltype(sch)::realStability; });
    for (real_t f : {real_t(0.98), real_t(1.02)}) {
      LinearDecay sys(g, -1);
      sys.u.fill(1);
      TimeIntegrator rk(s);
      for (int m = 0; m < 200; ++m) rk.step(sys, 0, f * zmax);
      const double amp = std::abs(sys.u(0, 0, 0));
      std::printf("  %s: dt*lambda = %.3f  |u| after 200 steps %.2e\n", toString(s), -f * zmax, amp);
      if (f < 1) EXPECT_LT(amp, 1) << toString(s);
      else EXPECT_GT(amp, 1) << toString(s);
    }
  }
}

TEST(StableDt, UniformGridFormulas) {
  const Grid g(meshSpec(Mesh::Uniform, 0)); // x, z periodic; y walls
  Field u(g, "u", Loc::FaceX), v(g, "v", Loc::FaceY), w(g, "w", Loc::FaceZ);
  u.fill(2);
  v.fill(-1);
  w.fill(real_t(0.5));
  const double dx = g.x().dx(0), dy = g.y().dx(0), dz = g.z().dx(0);
  const real_t nu = real_t(0.01);
  const DtLimits lim = stableDt(u, v, w, nu, {real_t(0.7), real_t(1.5)});
  const double conv = 0.7 / (2 / dx + 1 / dy + 0.5 / dz);
  const double visc = 1.5 / (nu * 4 * (1 / (dx * dx) + 1 / (dy * dy) + 1 / (dz * dz)));
  EXPECT_NEAR(lim.convective / conv, 1, 1e-5);
  EXPECT_NEAR(lim.viscous / visc, 1, 1e-5);
  EXPECT_EQ(lim.dt, std::min(lim.convective, lim.viscous));

  u.fill(0), v.fill(0), w.fill(0);
  const DtLimits none = stableDt(u, v, w, 0, {real_t(0.5), real_t(1), real_t(0.1)});
  EXPECT_EQ(none.dt, real_t(0.1));
}

TEST(StableDt, ViscousLimitIsStableOnStretchedGrid) {
  // Grid-scale noise, many steps at 95% of the scheme's limit: no growth.
  const Grid g(meshSpec(Mesh::Stretched, 1));
  const real_t nu = real_t(0.05);
  for (TimeScheme s : kSchemes) {
    Heat heat(g, nu);
    const Range3 r = heat.phi.active();
    for (int k = r.k0; k < r.k1; ++k)
      for (int j = r.j0; j < r.j1; ++j)
        for (int i = r.i0; i < r.i1; ++i)
          heat.phi(i, j, k) = real_t(((i + j + k) % 2 ? 1 : -1) * (1 + 0.1 * ((7 * i + 3 * j + k) % 5)));
    heat.phi.fillGhosts();
    const double m0 = maxAbs(heat.phi);
    const real_t zmax = dispatchTimeScheme(s, [](auto sch) { return decltype(sch)::realStability; });
    Field u(g, "u", Loc::FaceX), v(g, "v", Loc::FaceY), w(g, "w", Loc::FaceZ);
    const DtLimits lim = stableDt(u, v, w, nu, {real_t(0.5), real_t(0.95) * zmax});
    TimeIntegrator rk(s);
    for (int m = 0; m < 400; ++m) rk.step(heat, 0, lim.dt);
    const double m1 = maxAbs(heat.phi);
    std::printf("  %s: max|phi| %.2e -> %.2e after 400 steps\n", toString(s), m0, m1);
    EXPECT_LT(m1, m0) << toString(s);
  }
}
