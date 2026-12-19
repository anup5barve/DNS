#include "Mms.hpp"
#include "operators/Operators.hpp"
#include "solver/FractionalStep.hpp"
#include "time/StableDt.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>

using namespace dns;
using namespace dns::test;

namespace {

using Fn = std::function<double(const double*)>;

const Mesh kMeshes[] = {Mesh::Uniform, Mesh::Stretched};
const TimeScheme kSchemes[] = {TimeScheme::RK2, TimeScheme::RK3};

// Relative divergence left by a projection, |div u| / |div u*|, is the Poisson
// residual: rtol up to recurrence drift (both precisions).
const double kDivTol = 10 * PoissonOptions{}.rtol;

// Velocity fields, no-slip on every wall side (optionally a moving z-hi lid).
struct Flow {
  Grid grid;
  FieldRegistry fields;
  explicit Flow(const GridSpec& gs, real_t lid = 0) : grid(gs), fields(grid) {
    fields.addVelocity();
    for (int d = 0; d < 3; ++d) {
      if (grid.axis(d).periodic()) continue;
      for (Side s : {Side::Lo, Side::Hi}) {
        const real_t uw = d == 2 && s == Side::Hi ? lid : real_t(0);
        setNoSlipWall(u(0), u(1), u(2), d, s, {uw, 0, 0});
      }
    }
  }
  Field& u(int d) { return fields.get(d == 0 ? "u" : d == 1 ? "v" : "w"); }
};

void setActive(Field& f, const Fn& fn) {
  const Range3 r = f.active();
  double x[3];
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        point(f, i, j, k, x);
        f(i, j, k) = real_t(fn(x));
      }
}

// Smooth, not divergence-free.
void setRoughVelocity(Flow& fl) {
  setActive(fl.u(0), [](const double* x) { return std::sin(2.1 * x[0] + 0.3) * std::cos(1.7 * x[1]) + 0.4 * x[2]; });
  setActive(fl.u(1), [](const double* x) { return std::cos(1.3 * x[0]) * std::sin(2.4 * x[2] + 0.5) - 0.3 * x[1]; });
  setActive(fl.u(2), [](const double* x) { return std::sin(1.9 * x[1] + 0.2) * std::cos(0.8 * x[0]) + 0.2 * x[0] * x[2]; });
  for (int d = 0; d < 3; ++d) fl.u(d).fillGhosts();
}

double rmsDivergence(Flow& fl) {
  Field div(fl.grid, "div", Loc::Cell);
  divergence(fl.u(0), fl.u(1), fl.u(2), div);
  const Range3 r = fl.grid.cells();
  double s = 0;
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        const double v = double(fl.grid.x().dx(i)) * fl.grid.y().dx(j) * fl.grid.z().dx(k);
        s += v * double(div(i, j, k)) * div(i, j, k);
      }
  return std::sqrt(s / fl.grid.volume());
}

// Sum over the active faces of (control volume) * u_d.
double momentum(Flow& fl, int d) {
  const Field& f = fl.u(d);
  const Range3 r = f.active();
  double s = 0;
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        const int c[3] = {i, j, k};
        double v = 1;
        for (int e = 0; e < 3; ++e)
          v *= e == d ? fl.grid.axis(e).dxf(c[e]) : fl.grid.axis(e).dx(c[e]);
        s += v * f(i, j, k);
      }
  return s;
}

} // namespace

TEST(FractionalStep, Setup) {
  Flow fl(meshSpec(Mesh::Stretched, 0));
  FractionalStep fs(fl.fields, {});
  EXPECT_TRUE(fl.fields.has("p"));
  EXPECT_EQ(fs.p().bc()(0, Side::Lo).type, BCType::Neumann); // x walls
  EXPECT_EQ(fs.p().bc()(1, Side::Hi).type, BCType::Periodic);
  EXPECT_THROW(fs.project(0), std::invalid_argument);

  Grid g(meshSpec(Mesh::Stretched, 0));
  FieldRegistry noBCs(g);
  noBCs.addVelocity();
  EXPECT_THROW(FractionalStep(noBCs, {}), std::invalid_argument);
}

// u* = U0 + grad(phi) with U0 constant along periodic axes (discretely
// solenoidal): the projection must return U0 and p = phi - mean(phi).
TEST(FractionalStep, ProjectionRemovesGradientPart) {
  for (Mesh mesh : kMeshes) {
    Flow fl(meshSpec(mesh, 1));
    FractionalStep fs(fl.fields, {});
    double U0[3];
    for (int d = 0; d < 3; ++d) U0[d] = fl.grid.axis(d).periodic() ? 0.7 - 0.5 * d : 0.0;

    Field phi(fl.grid, "phi", Loc::Cell);
    for (int d = 0; d < 3; ++d)
      if (!fl.grid.axis(d).periodic()) phi.setBC(d, BC::neumann(0));
    const Fn phiFn = [](const double* x) {
      return std::cos(1.3 * x[0] + 0.2) * std::sin(2.0 * x[1] + 0.4) + 0.5 * std::cos(1.7 * x[2]);
    };
    setActive(phi, phiFn);
    phi.fillGhosts();
    for (int d = 0; d < 3; ++d) {
      fl.u(d).fill(real_t(U0[d]));
      gradient(phi, d, fl.u(d), 1, Assign::Add);
      fl.u(d).fillGhosts();
    }

    const double div0 = rmsDivergence(fl);
    const ProjectionStats st = fs.project(1);
    const double div1 = rmsDivergence(fl);

    double phiMean = 0;
    const Range3 c = fl.grid.cells();
    for (int k = c.k0; k < c.k1; ++k)
      for (int j = c.j0; j < c.j1; ++j)
        for (int i = c.i0; i < c.i1; ++i)
          phiMean += double(fl.grid.x().dx(i)) * fl.grid.y().dx(j) * fl.grid.z().dx(k) * phi(i, j, k);
    phiMean /= fl.grid.volume();

    double eu = 0;
    for (int d = 0; d < 3; ++d) eu = std::max(eu, errors(fl.u(d), [&](const double*) { return U0[d]; }).max);
    double ep = 0;
    for (int k = c.k0; k < c.k1; ++k)
      for (int j = c.j0; j < c.j1; ++j)
        for (int i = c.i0; i < c.i1; ++i)
          ep = std::max(ep, std::abs(fs.p()(i, j, k) - (phi(i, j, k) - phiMean)));

    std::printf("  %-9s: div %.2e -> %.2e (ratio %.1e, %d it)  |u-U0| %.1e  |p-phi| %.1e\n",
                toString(mesh), div0, div1, div1 / div0, st.poisson.iterations, eu, ep);
    EXPECT_TRUE(st.poisson.converged);
    EXPECT_NEAR(st.divBefore / div0, 1, 1e-4);
    EXPECT_LT(div1 / div0, kDivTol);
    const double tolField = sizeof(real_t) == 8 ? 1e-6 : 2e-3;
    EXPECT_LT(eu, tolField);
    EXPECT_LT(ep, tolField);
  }
}

// After every RK step, div(u) is at solver tolerance relative to div(u*) of
// the last stage, on wall-bounded uniform and stretched grids with a lid.
TEST(FractionalStep, DivergenceAtSolverToleranceAfterSteps) {
  for (Mesh mesh : kMeshes)
    for (TimeScheme scheme : kSchemes) {
      Flow fl(meshSpec(mesh, 0), real_t(1));
      FlowOptions opt;
      opt.nu = real_t(0.02);
      opt.advection = AdvectionScheme::QUICK;
      FractionalStep fs(fl.fields, opt);
      setRoughVelocity(fl);
      fs.project(1);

      TimeIntegrator rk(scheme);
      real_t t = 0;
      double worst = 0, divStar = 0;
      bool converged = true;
      for (int n = 0; n < 10; ++n) {
        const real_t dt = stableDt(fl.u(0), fl.u(1), fl.u(2), opt.nu).dt;
        rk.step(fs, t, dt);
        t += dt;
        const ProjectionStats& st = fs.lastProjection();
        converged = converged && st.poisson.converged;
        divStar = st.divBefore;
        worst = std::max(worst, rmsDivergence(fl) / st.divBefore);
        EXPECT_NEAR(rmsDivergence(fl), fs.divergenceNorm(), 1e-3 * st.divBefore);
      }
      std::printf("  %-9s %s: t %.3f  |div u*| %.2e  max |div u|/|div u*| %.1e\n",
                  toString(mesh), toString(scheme), t, divStar, worst);
      EXPECT_TRUE(converged);
      EXPECT_GT(divStar, 0);
      EXPECT_LT(worst, kDivTol);
      EXPECT_TRUE(std::isfinite(errors(fs.p(), [](const double*) { return 0.0; }).max));
    }
}

// Fully periodic stretched box: advection, diffusion and the pressure gradient
// are conservative, so momentum changes only by the body force, V f t.
TEST(FractionalStep, MomentumBalancePeriodic) {
  GridSpec gs;
  gs.x = {16, 0.0, 2.0, {StretchType::Geometric, Cluster::Both, 2.0, 1.2}, true};
  gs.y = {12, 0.0, 1.0, {}, true};
  gs.z = {8, 0.0, 1.5, {StretchType::Geometric, Cluster::Both, 2.0, 1.15}, true};
  for (TimeScheme scheme : kSchemes) {
    Flow fl(gs);
    FlowOptions opt;
    opt.nu = real_t(0.01);
    opt.advection = AdvectionScheme::QUICK;
    opt.bodyForce = {real_t(0.3), 0, real_t(-0.1)};
    FractionalStep fs(fl.fields, opt);
    setActive(fl.u(0), [](const double* x) { return 0.5 + std::sin(kPi * x[0]) * std::cos(2 * kPi * x[1]); });
    setActive(fl.u(1), [](const double* x) { return std::sin(4 * kPi * x[2] / 1.5) * std::cos(kPi * x[0]); });
    setActive(fl.u(2), [](const double* x) { return -0.2 + std::sin(2 * kPi * x[1]); });
    fs.fillGhosts();
    fs.project(1);

    double M0[3];
    for (int d = 0; d < 3; ++d) M0[d] = momentum(fl, d);
    TimeIntegrator rk(scheme);
    real_t t = 0;
    for (int n = 0; n < 10; ++n) {
      const real_t dt = stableDt(fl.u(0), fl.u(1), fl.u(2), opt.nu).dt;
      rk.step(fs, t, dt);
      t += dt;
    }
    double err = 0;
    for (int d = 0; d < 3; ++d)
      err = std::max(err, std::abs(momentum(fl, d) - (M0[d] + fl.grid.volume() * opt.bodyForce[d] * t)));
    std::printf("  %s: t %.3f  momentum balance error %.1e\n", toString(scheme), double(t), err);
    EXPECT_LT(err, sizeof(real_t) == 8 ? 1e-11 : 1e-4);
  }
}
