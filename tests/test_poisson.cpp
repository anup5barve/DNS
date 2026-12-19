#include "Mms.hpp"
#include "operators/Operators.hpp"
#include "poisson/PcgSolver.hpp"

#include <gtest/gtest.h>

#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dns;
using namespace dns::test;

namespace {

using Fn = std::function<double(const double*)>;

const Mesh kMeshes[] = {Mesh::Uniform, Mesh::Stretched};

double cellVolume(const Grid& g, int i, int j, int k) {
  return double(g.x().dx(i)) * g.y().dx(j) * g.z().dx(k);
}

void setCells(Field& f, const Fn& fn) {
  const Range3 r = f.grid().cells();
  double x[3];
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        point(f, i, j, k, x);
        f(i, j, k) = real_t(fn(x));
      }
}

double volumeMean(const Grid& g, const Fn& fn) {
  const Range3 r = g.cells();
  double s = 0, x[3];
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        x[0] = g.x().xc(i), x[1] = g.y().xc(j), x[2] = g.z().xc(k);
        s += cellVolume(g, i, j, k) * fn(x);
      }
  return s / g.volume();
}

double volumeMean(const Field& f) {
  const Range3 r = f.grid().cells();
  double s = 0;
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) s += cellVolume(f.grid(), i, j, k) * f(i, j, k);
  return s / f.grid().volume();
}

// Residual of laplacian(p) = rhs - compatibility, recomputed with the
// operator the projection uses, relative to rhs; volume-weighted RMS norms as
// in PoissonOptions.
double trueResidual(const Field& p, const Field& rhs, real_t compatibility) {
  Field lap(p.grid(), "lap", Loc::Cell);
  laplacian(p, lap);
  const Range3 r = p.grid().cells();
  double err = 0, scale = 0;
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        const double v = cellVolume(p.grid(), i, j, k);
        const double e = double(lap(i, j, k)) - (rhs(i, j, k) - compatibility);
        err += v * e * e;
        scale += v * double(rhs(i, j, k)) * rhs(i, j, k);
      }
  return std::sqrt(err / scale);
}

// The recurrence residual may drift from the true one by round-off. In single
// precision, evaluating the Laplacian itself has a floor of ~eps |p| / h^2
// (~1e-3 relative on the fine stretched grids), above 10 rtol.
const double kResidualTol = sizeof(real_t) == 8 ? 10 * PoissonOptions{}.rtol : 5e-3;

// Solves lap(p) = lap(exact) from p = 0 with `setBC` applied to p; returns the
// error against exact (shifted to zero mean when singular).
Errors solveMms(const Grid& g, const std::function<void(Field&)>& setBC, const Fn& exact,
                const Fn& lapExact, PoissonStats& st) {
  Field p(g, "p", Loc::Cell), rhs(g, "rhs", Loc::Cell);
  setBC(p);
  setCells(rhs, lapExact);
  PcgSolver pcg(g);
  st = pcg.solve(p, rhs);
  EXPECT_TRUE(st.converged) << "residual " << st.residual << " after " << st.iterations;
  EXPECT_LT(trueResidual(p, rhs, st.compatibility), kResidualTol);
  const double shift = st.singular ? volumeMean(g, exact) : 0;
  return errors(p, [&](const double* x) { return exact(x) - shift; });
}

Fn mmsLap(const Mms& m) {
  return [m](const double* x) { return m.d2(0, x) + m.d2(1, x) + m.d2(2, x); };
}

std::string itersLabel(const std::vector<int>& it) {
  std::string s = " (it";
  for (int n : it) s += " " + std::to_string(n);
  return s + ")";
}

} // namespace

// ---- Order of accuracy ------------------------------------------------------------

// Seeds pick the wall BCs (makeMms): uniform y walls are Dirichlet for seed 0 and
// Neumann (singular, x/z periodic) for seed 1; stretched x/z walls are Neumann
// (singular, y periodic) for seed 0 and Dirichlet for seed 1.
TEST(Poisson, PcgSecondOrderManufactured) {
  for (Mesh mesh : kMeshes)
    for (int seed : {0, 1}) {
      std::vector<Errors> err;
      std::vector<int> iters;
      bool singular = false;
      for (int l = kFirstLevel; l < kLevels; ++l) {
        const Grid g(meshSpec(mesh, l));
        const Mms m = makeMms(g, Loc::Cell, seed);
        PoissonStats st;
        err.push_back(solveMms(g, [&](Field& p) { setBCs(p, m); },
                               [&](const double* x) { return m.value(x); }, mmsLap(m), st));
        iters.push_back(st.iterations);
        singular = st.singular;
      }
      EXPECT_EQ(singular, (mesh == Mesh::Uniform) == (seed == 1));
      expectOrder(convergence(std::string("pcg ") + toString(mesh) + " seed " +
                                  std::to_string(seed) + (singular ? " singular" : "") +
                                  itersLabel(iters),
                              err),
                  2);
    }
}

TEST(Poisson, PcgInhomogeneousNeumannStretched) {
  // Neumann x/z walls with constant non-zero gradients: exact = mms + qx x + qz z.
  const double qx = 0.7, qz = -1.3;
  std::vector<Errors> err;
  for (int l = kFirstLevel; l < kLevels; ++l) {
    const Grid g(meshSpec(Mesh::Stretched, l));
    const Mms m = makeMms(g, Loc::Cell, 0);
    PoissonStats st;
    err.push_back(solveMms(
        g,
        [&](Field& p) {
          p.setBC(0, BC::neumann(real_t(qx)));
          p.setBC(2, BC::neumann(real_t(qz)));
        },
        [&](const double* x) { return m.value(x) + qx * x[0] + qz * x[2]; }, mmsLap(m), st));
    EXPECT_TRUE(st.singular);
  }
  expectOrder(convergence("pcg stretched neumann q!=0", err), 2);
}

// ---- Singular problems ------------------------------------------------------------

TEST(Poisson, IncompatibleRhsIsProjected) {
  const Grid g(meshSpec(Mesh::Stretched, 0));
  const Mms m = makeMms(g, Loc::Cell, 0); // all walls Neumann
  Field p(g, "p", Loc::Cell), rhs(g, "rhs", Loc::Cell);
  setBCs(p, m);
  const Fn lap = mmsLap(m);
  setCells(rhs, [&](const double* x) { return lap(x) + 1.0; });

  PcgSolver pcg(g);
  const PoissonStats st = pcg.solve(p, rhs);
  EXPECT_TRUE(st.converged);
  EXPECT_TRUE(st.singular);
  EXPECT_NEAR(st.compatibility, 1.0, 2e-2); // 1 + O(h^2) from the mms part
  EXPECT_LT(trueResidual(p, rhs, st.compatibility), kResidualTol);
  EXPECT_LT(std::abs(volumeMean(p)), 1e2 * std::numeric_limits<real_t>::epsilon());
}

TEST(Poisson, WarmStartFromSolutionDoesNoWork) {
  const Grid g(meshSpec(Mesh::Stretched, 0));
  const Mms m = makeMms(g, Loc::Cell, 1);
  Field p(g, "p", Loc::Cell), rhs(g, "rhs", Loc::Cell);
  setBCs(p, m);
  setCells(rhs, mmsLap(m));
  PcgSolver pcg(g);
  const PoissonStats first = pcg.solve(p, rhs);
  const PoissonStats again = pcg.solve(p, rhs);
  EXPECT_GT(first.iterations, 20);
  EXPECT_LT(again.iterations, first.iterations / 4);
  EXPECT_TRUE(again.converged);
}

TEST(Poisson, SingleCellPeriodicAxis) {
  // Quasi-2-D: z periodic with one cell, so z couples a cell to itself only.
  std::vector<Errors> err;
  for (int l = kFirstLevel; l < kLevels; ++l) {
    GridSpec gs = meshSpec(Mesh::Stretched, l);
    gs.z = {1, 0.0, 0.1, {}, true};
    const Grid g(gs);
    Mms m = makeMms(g, Loc::Cell, 1); // x Dirichlet
    for (auto& t : m.terms) t.k[2] = 0, t.ph[2] = kPi / 2;
    PoissonStats st;
    err.push_back(solveMms(g, [&](Field& p) { setBCs(p, m); },
                           [&](const double* x) { return m.value(x); }, mmsLap(m), st));
  }
  expectOrder(convergence("pcg stretched nz=1", err), 2);
}

// ---- API ----------------------------------------------------------------------------

TEST(Poisson, Factory) {
  const Grid g(meshSpec(Mesh::Uniform, 0));
  EXPECT_EQ(poissonTypeFromString("pcg"), PoissonType::PCG);
  EXPECT_STREQ(toString(PoissonType::PCG), "pcg");
  EXPECT_THROW(poissonTypeFromString("sor"), std::invalid_argument);
  EXPECT_STREQ(makePoissonSolver(PoissonType::PCG, g)->name(), "pcg");
}

TEST(Poisson, RejectsBadInput) {
  const Grid g(meshSpec(Mesh::Uniform, 0));
  PcgSolver pcg(g);
  Field p(g, "p", Loc::Cell), rhs(g, "rhs", Loc::Cell), u(g, "u", Loc::FaceX);
  EXPECT_THROW(pcg.solve(p, rhs), std::invalid_argument); // y BCs unset
  p.setBC(1, BC::neumann(0));
  EXPECT_THROW(pcg.solve(u, rhs), std::invalid_argument);
  EXPECT_THROW(pcg.solve(p, u), std::invalid_argument);
  EXPECT_THROW(pcg.solve(p, p), std::invalid_argument);

  const Grid other(meshSpec(Mesh::Uniform, 0));
  Field q(other, "q", Loc::Cell);
  q.setBC(1, BC::neumann(0));
  EXPECT_THROW(pcg.solve(q, rhs), std::invalid_argument);
  EXPECT_NO_THROW(pcg.solve(p, rhs));
}
