#include "Mms.hpp"
#include "operators/advection/Advection.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dns;
using namespace dns::test;

namespace {

const Loc kLocs[] = {Loc::Cell, Loc::FaceX, Loc::FaceY, Loc::FaceZ};
const Mesh kMeshes[] = {Mesh::Uniform, Mesh::Stretched};
const AdvectionScheme kSchemes[] = {AdvectionScheme::Central2, AdvectionScheme::Upwind1,
                                    AdvectionScheme::QUICK};

int expectedOrder(AdvectionScheme s) { return s == AdvectionScheme::Upwind1 ? 1 : 2; }

// Velocity on the staggered grid from manufactured solutions (mean flow + waves,
// so the velocity changes sign and both upwind branches are exercised).
struct Velocity {
  Field u, v, w;
  Mms m[3];
  explicit Velocity(const Grid& g)
      : u(g, "u", Loc::FaceX), v(g, "v", Loc::FaceY), w(g, "w", Loc::FaceZ) {
    Field* c[3] = {&u, &v, &w};
    for (int d = 0; d < 3; ++d) {
      m[d] = makeMms(g, Loc(int(Loc::FaceX) + d), d + 1);
      setField(*c[d], m[d]);
    }
  }
};

// Exact div(u phi) = sum_d (du_d/dx_d phi + u_d dphi/dx_d).
double exactAdvection(const Velocity& vel, const Mms& phi, const double* x) {
  double s = 0;
  for (int d = 0; d < 3; ++d)
    s += vel.m[d].d1(d, x) * phi.value(x) + vel.m[d].value(x) * phi.d1(d, x);
  return s;
}

GridSpec periodicStretched() {
  GridSpec gs;
  gs.x = {20, 0.0, 2.0, {StretchType::Tanh, Cluster::Both, 2.0, 1.0}, true};
  gs.y = {14, -1.0, 1.0, {StretchType::Geometric, Cluster::Both, 2.0, 1.15}, true};
  gs.z = {9, 0.0, 1.5, {StretchType::Geometric, Cluster::Lower, 2.0, 1.1}, true};
  return gs;
}

// Sum of control volume * f (or |f|) over the active points.
double volumeIntegral(const Field& f, bool absolute = false) {
  const Grid& g = f.grid();
  const Range3 r = f.active();
  double s = 0;
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        const int p[3] = {i, j, k};
        double vol = 1;
        for (int d = 0; d < 3; ++d) vol *= f.stag(d) ? g.axis(d).dxf(p[d]) : g.axis(d).dx(p[d]);
        s += vol * (absolute ? std::abs(double(f(i, j, k))) : double(f(i, j, k)));
      }
  return s;
}

// Max |interp - exact| over the flux points of a periodic 1-D axis, both
// velocity signs; staggered = transported values on faces, fluxes at centres.
template <class S> Errors interpError(const AxisSpec& spec, bool staggered) {
  const int ng = 3;
  const Axis ax(spec, ng);
  const AxisView a = ax.view();
  const real_t* X = staggered ? a.xf_ : a.xc_;
  auto phi = [&](double x) { return std::sin(2 * kPi * x / ax.length() + 0.3) + 0.5; };
  std::vector<real_t> q(ax.n() + 1 + 2 * ng);
  for (int m = -ng; m <= ax.n() + (staggered ? ng : ng - 1); ++m) q[m + ng] = real_t(phi(X[m]));

  Errors err;
  for (int m = 0; m < ax.n(); ++m) {
    const real_t xq = staggered ? a.xc(m - 1) : a.xf(m);
    for (real_t vel : {real_t(1), real_t(-1)}) {
      const double e = std::abs(double(S::interp(&q[m + ng], 1, X, m, xq, vel)) - phi(xq));
      err.max = std::max(err.max, e);
      err.mean += e / (2 * ax.n());
    }
  }
  return err;
}

} // namespace

// ---- Scheme interpolation (1-D) -------------------------------------------------------

template <class S> void checkInterpOrder(const char* name, double p) {
  const AxisSpec specs[] = {
      {0, 0.0, 2.0, {}, true},
      {0, 0.0, 2.0, {StretchType::Tanh, Cluster::Both, 2.5, 1.0}, true},
  };
  for (const AxisSpec& base : specs)
    for (bool stag : {false, true}) {
      std::vector<Errors> err;
      for (int n : {32, 64, 128}) {
        AxisSpec s = base;
        s.n = n;
        err.push_back(interpError<S>(s, stag));
      }
      const Orders o = convergence(std::string("interp ") + name + " " +
                                       toString(base.stretch.type) +
                                       (stag ? " faces->centres" : " centres->faces"),
                                   err);
      EXPECT_GT(o.max, p - 0.15);
      EXPECT_LT(o.max, p + 0.3);
    }
}

TEST(Schemes, InterpolationOrder) {
  checkInterpOrder<scheme::Central2>("central2", 2);
  checkInterpOrder<scheme::Upwind1>("upwind1", 1);
  if (sizeof(real_t) == 8) checkInterpOrder<scheme::Quick>("quick", 3);
}

TEST(Schemes, QuickUniformWeights) {
  // Classic QUICK on a uniform grid: 6/8 upwind, 3/8 downwind, -1/8 far upwind.
  const real_t X[4] = {0, 1, 2, 3};
  const real_t q[4] = {1, 10, 100, 1000};
  // flux between points 1 and 2; q points at point 2
  EXPECT_NEAR(scheme::Quick::interp(q + 2, 1, X, 2, real_t(1.5), 1),
              (-1 * 1 + 6 * 10 + 3 * 100) / 8.0, 1e-4);
  EXPECT_NEAR(scheme::Quick::interp(q + 2, 1, X, 2, real_t(1.5), -1),
              (3 * 10 + 6 * 100 - 1 * 1000) / 8.0, 1e-4);
  EXPECT_EQ(scheme::Upwind1::interp(q + 2, 1, X, 2, real_t(1.5), 1), real_t(10));
  EXPECT_EQ(scheme::Upwind1::interp(q + 2, 1, X, 2, real_t(1.5), -1), real_t(100));
}

// ---- Advection operator: order of accuracy -------------------------------------------

TEST(Advection, OrderOfAccuracy) {
  for (AdvectionScheme sch : kSchemes)
    for (Mesh mesh : kMeshes)
      for (Loc loc : kLocs) {
        std::vector<Errors> err;
        for (int l = kFirstLevel; l < kLevels; ++l) {
          const Grid g(meshSpec(mesh, l));
          const Velocity vel(g);
          Field phi(g, "phi", loc), out(g, "adv", loc);
          const Mms m = makeMms(g, loc, 0);
          setField(phi, m);
          advection(sch, vel.u, vel.v, vel.w, phi, out);
          err.push_back(errors(out, [&](const double* x) { return exactAdvection(vel, m, x); }));
        }
        expectOrder(convergence(std::string("adv ") + toString(sch) + " " + toString(loc) + " " +
                                    toString(mesh),
                                err),
                    expectedOrder(sch));
      }
}

TEST(Advection, MomentumSelfAdvection) {
  // phi is the velocity component itself (the nonlinear term of the momentum
  // equation), on the stretched mesh.
  for (AdvectionScheme sch : kSchemes) {
    std::vector<Errors> err[3];
    for (int l = kFirstLevel; l < kLevels; ++l) {
      const Grid g(meshSpec(Mesh::Stretched, l));
      const Velocity vel(g);
      const Field* c[3] = {&vel.u, &vel.v, &vel.w};
      for (int d = 0; d < 3; ++d) {
        Field out(g, "adv", c[d]->loc());
        advection(sch, vel.u, vel.v, vel.w, *c[d], out);
        err[d].push_back(errors(out, [&](const double* x) { return exactAdvection(vel, vel.m[d], x); }));
      }
    }
    for (int d = 0; d < 3; ++d)
      expectOrder(convergence(std::string("adv ") + toString(sch) + " " + "uvw"[d] + "u_j stretched", err[d]),
                  expectedOrder(sch));
  }
}

// ---- Discrete properties ----------------------------------------------------------------

TEST(Advection, ConservativeOnPeriodicStretchedGrid) {
  const Grid g(periodicStretched());
  const Velocity vel(g);
  for (AdvectionScheme sch : kSchemes)
    for (Loc loc : kLocs) {
      Field phi(g, "phi", loc), out(g, "adv", loc);
      setField(phi, makeMms(g, loc, 1));
      advection(sch, vel.u, vel.v, vel.w, phi, out);
      EXPECT_LT(std::abs(volumeIntegral(out)),
                100 * std::numeric_limits<real_t>::epsilon() * volumeIntegral(out, true))
          << toString(sch) << " " << toString(loc);
    }
}

TEST(Advection, ConstantScalarGivesConstantTimesDivergence) {
  // Interpolation weights sum to one, so div(u c) = c D(u) for every scheme.
  for (Mesh mesh : kMeshes) {
    const Grid g(meshSpec(mesh, 0));
    const Velocity vel(g);
    Field c(g, "c", Loc::Cell), div(g, "div", Loc::Cell), out(g, "adv", Loc::Cell);
    c.fill(real_t(1.7));
    divergence(vel.u, vel.v, vel.w, div);
    for (AdvectionScheme sch : kSchemes) {
      advection(sch, vel.u, vel.v, vel.w, c, out);
      double err = 0, scale = 0;
      const Range3 r = g.cells();
      for (int k = r.k0; k < r.k1; ++k)
        for (int j = r.j0; j < r.j1; ++j)
          for (int i = r.i0; i < r.i1; ++i) {
            err = std::max(err, std::abs(double(out(i, j, k) - real_t(1.7) * div(i, j, k))));
            scale = std::max(scale, std::abs(double(out(i, j, k))));
          }
      EXPECT_LT(err, 1e3 * std::numeric_limits<real_t>::epsilon() * scale)
          << toString(sch) << " " << toString(mesh);
    }
  }
}

TEST(Advection, SchemesDifferAndAddMode) {
  const Grid g(meshSpec(Mesh::Stretched, 0));
  const Velocity vel(g);
  Field phi(g, "phi", Loc::Cell);
  setField(phi, makeMms(g, Loc::Cell, 0));
  Field a(g, "a", Loc::Cell), b(g, "b", Loc::Cell), sum(g, "s", Loc::Cell);
  advection(AdvectionScheme::Central2, vel.u, vel.v, vel.w, phi, a);
  advection(AdvectionScheme::QUICK, vel.u, vel.v, vel.w, phi, b);
  sum.fill(1);
  advection(AdvectionScheme::QUICK, vel.u, vel.v, vel.w, phi, sum, real_t(2), Assign::Add);
  double diff = 0, errAdd = 0;
  const Range3 r = g.cells();
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        diff = std::max(diff, std::abs(double(a(i, j, k) - b(i, j, k))));
        errAdd = std::max(errAdd, std::abs(double(sum(i, j, k) - (1 + 2 * b(i, j, k)))));
      }
  EXPECT_GT(diff, 1e-3);
  EXPECT_LT(errAdd, 1e-4);
}

// ---- Runtime selection ------------------------------------------------------------------

TEST(Advection, SchemeNamesAndDispatch) {
  for (AdvectionScheme s : kSchemes) EXPECT_EQ(advectionSchemeFromString(toString(s)), s);
  EXPECT_EQ(advectionSchemeFromString("QUICK"), AdvectionScheme::QUICK);
  EXPECT_EQ(advectionSchemeFromString("Upwind"), AdvectionScheme::Upwind1);
  EXPECT_EQ(advectionSchemeFromString("central"), AdvectionScheme::Central2);
  EXPECT_THROW(advectionSchemeFromString("weno5"), std::invalid_argument);

  EXPECT_EQ(ghostsNeeded(AdvectionScheme::Central2), 1);
  EXPECT_EQ(ghostsNeeded(AdvectionScheme::Upwind1), 1);
  EXPECT_EQ(ghostsNeeded(AdvectionScheme::QUICK), 2);
  EXPECT_THROW(ghostsNeeded(AdvectionScheme(42)), std::invalid_argument);
}

TEST(Advection, ValidatesInputs) {
  GridSpec gs = meshSpec(Mesh::Uniform, 0);
  const Grid g(gs);
  Field u(g, "u", Loc::FaceX), v(g, "v", Loc::FaceY), w(g, "w", Loc::FaceZ);
  Field c(g, "c", Loc::Cell), out(g, "o", Loc::Cell);
  const auto Q = AdvectionScheme::QUICK;
  EXPECT_THROW(advection(Q, v, u, w, c, out), std::invalid_argument);
  EXPECT_THROW(advection(Q, u, v, w, c, u), std::invalid_argument);
  EXPECT_THROW(advection(Q, u, v, w, c, c), std::invalid_argument);
  EXPECT_THROW(advection(Q, u, v, w, u, u), std::invalid_argument);

  gs.ng = 1;
  const Grid thin(gs);
  Field tu(thin, "u", Loc::FaceX), tv(thin, "v", Loc::FaceY), tw(thin, "w", Loc::FaceZ);
  Field tc(thin, "c", Loc::Cell), to(thin, "o", Loc::Cell);
  EXPECT_THROW(advection(Q, tu, tv, tw, tc, to), std::invalid_argument);
  EXPECT_NO_THROW(advection(AdvectionScheme::Upwind1, tu, tv, tw, tc, to));
}
