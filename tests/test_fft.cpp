// FFTs and the FFT/tridiagonal Poisson solver. The solver is checked against
// PcgSolver converged to round-off on the same discrete problem, for every BC
// and line-direction path (walls, cyclic, 2-D, a wall along x), and by its
// residual.

#include "fft/Fft.hpp"
#include "operators/Operators.hpp"
#include "poisson/FftSolver.hpp"
#include "poisson/PcgSolver.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <complex>
#include <functional>
#include <string>
#include <vector>

using namespace dns;
using cd = std::complex<double>;

namespace fft_test {

constexpr bool kDouble = sizeof(real_t) == 8;
const double kPi = 3.14159265358979323846;

double hash(int i, int j, int k) { // deterministic pseudo-random in [-1, 1]
  unsigned h = unsigned(i) * 73856093u ^ unsigned(j) * 19349663u ^ unsigned(k) * 83492791u;
  h ^= h >> 13, h *= 0x5bd1e995u, h ^= h >> 15;
  return double(h % 20001u) / 10000.0 - 1;
}

std::vector<cd> naiveDft(const std::vector<cd>& x, int sign) {
  const int n = int(x.size());
  std::vector<cd> y(n);
  for (int k = 0; k < n; ++k)
    for (int m = 0; m < n; ++m) y[k] += x[m] * std::polar(1.0, sign * 2 * kPi * double(k) * m / n);
  return y;
}

AxisSpec periodicAxis(int n, double len) { return {n, 0.0, len, {}, true}; }
AxisSpec tanhAxis(int n, bool periodic) {
  return {n, -1.0, 1.0, {StretchType::Tanh, Cluster::Both, 2.0, 1.05}, periodic};
}

struct Case {
  std::string name;
  GridSpec gs;
  int lineDir;
  std::function<void(Field&)> setBC; // on p; wall directions only
};

// Solves lap(p) = rhs with both solvers; compares p, compatibility, residuals.
void compareWithPcg(const Case& c) {
  SCOPED_TRACE(c.name);
  const Grid g(c.gs);
  Field rhs(g, "rhs", Loc::Cell), pf(g, "pf", Loc::Cell), pp(g, "pp", Loc::Cell);
  c.setBC(pf);
  c.setBC(pp);
  const Range3 r = g.cells();
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) rhs(i, j, k) = real_t(hash(i, j, k));

  FftSolver fft(g);
  EXPECT_EQ(fft.lineDirection(), c.lineDir);
  PoissonOptions po;
  po.rtol = kDouble ? real_t(1e-13) : real_t(1e-6);
  PcgSolver pcg(g, po);
  const PoissonStats sf = fft.solve(pf, rhs);
  const PoissonStats sp = pcg.solve(pp, rhs);

  EXPECT_TRUE(sf.converged);
  // Single precision: PCG may stall on singular problems; then only the FFT residual is checked.
  const bool reference = kDouble || sp.converged;
  if (kDouble) EXPECT_TRUE(sp.converged);
  EXPECT_EQ(sf.singular, sp.singular);
  if (reference) EXPECT_NEAR(sf.compatibility, sp.compatibility, (kDouble ? 1e-12 : 1e-5) * (1 + std::abs(sp.compatibility)));
  EXPECT_LT(sf.residual, (kDouble ? 1e-11 : 1e-3) * sf.residual0) << "residual0 " << sf.residual0;

  double diff = 0, scale = 0;
  const Range3 a = pf.all(); // ghosts too: both fill them from the same BCs
  for (int k = a.k0; k < a.k1; ++k)
    for (int j = a.j0; j < a.j1; ++j)
      for (int i = a.i0; i < a.i1; ++i) {
        diff = std::max(diff, std::abs(double(pf(i, j, k)) - pp(i, j, k)));
        scale = std::max(scale, std::abs(double(pp(i, j, k))));
      }
  if (reference) EXPECT_LT(diff, (kDouble ? 1e-9 : 2e-3) * scale) << "max |p| " << scale;
  std::printf("  %-32s residual/rhs %.1e  |p_fft - p_pcg|/|p| %.1e  (pcg %d its%s)\n", c.name.c_str(),
              double(sf.residual / sf.residual0), diff / scale, sp.iterations,
              reference ? "" : ", not converged: not compared");
}

void neumannWalls(Field& p, int d, real_t lo, real_t hi) {
  p.setBC(d, Side::Lo, BC::neumann(lo));
  p.setBC(d, Side::Hi, BC::neumann(hi));
}

} // namespace fft_test

using namespace fft_test;

TEST(Fft, PlanMatchesNaiveDft) {
  for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 25, 30, 49, 64, 97, 120, 128}) {
    SCOPED_TRACE(n);
    const FftPlan plan(n);
    std::vector<cd> x(n), work(n);
    for (int m = 0; m < n; ++m) x[m] = cd(hash(m, n, 1), hash(m, n, 2));
    for (int sign : {-1, 1}) {
      std::vector<cd> y = x;
      sign < 0 ? plan.forward(y.data(), work.data()) : plan.inverse(y.data(), work.data());
      const std::vector<cd> ref = naiveDft(x, sign);
      double err = 0;
      for (int m = 0; m < n; ++m) err = std::max(err, std::abs(y[m] - ref[m]));
      EXPECT_LT(err, 1e-13 * n);
    }
  }
}

TEST(Fft, RealFft2DMatchesNaiveDftAndRoundTrips) {
  const int shapes[][3] = {{8, 6, 3}, {7, 5, 2}, {12, 1, 4}, {9, 4, 1}, {1, 1, 3}, {2, 3, 2}};
  for (const auto& s : shapes) {
    const int nA = s[0], nB = s[1], nT = s[2], nAh = nA / 2 + 1;
    SCOPED_TRACE(std::to_string(nA) + "x" + std::to_string(nB) + "x" + std::to_string(nT));
    RealFft2D f(nA, nB, nT);
    Array<real_t> x(f.realSize()), y(f.realSize());
    Array<Cplx> X(f.complexSize());
    fence();
    for (std::size_t m = 0; m < x.size(); ++m) x[m] = real_t(hash(int(m), nA, nB));

    f.forward(x, X);
    fence();
    double err = 0, mag = 0;
    for (int t = 0; t < nT; ++t)
      for (int kb = 0; kb < nB; ++kb)
        for (int ka = 0; ka < nAh; ++ka) {
          cd ref = 0;
          for (int b = 0; b < nB; ++b)
            for (int a = 0; a < nA; ++a)
              ref += double(x[(std::size_t(t) * nB + b) * nA + a]) *
                     std::polar(1.0, -2 * kPi * (double(ka) * a / nA + double(kb) * b / nB));
          const Cplx v = X[(std::size_t(t) * nB + kb) * nAh + ka];
          err = std::max(err, std::abs(cd(v.re, v.im) - ref));
          mag = std::max(mag, std::abs(ref));
        }
    EXPECT_LT(err, (kDouble ? 1e-13 : 1e-5) * (1 + mag));

    f.inverse(X, y);
    fence();
    err = 0;
    for (std::size_t m = 0; m < x.size(); ++m)
      err = std::max(err, std::abs(double(y[m]) / (nA * nB) - x[m]));
    EXPECT_LT(err, kDouble ? 1e-14 : 1e-6);
  }
}

TEST(FftSolver, MatchesPcgOnEveryPath) {
  const double L = 2 * kPi;
  std::vector<Case> cases;
  auto noWalls = [](Field&) {};
  // Channel: x, z periodic uniform; y tanh walls.
  {
    GridSpec gs{periodicAxis(16, L), tanhAxis(12, false), periodicAxis(8, L / 2)};
    cases.push_back({"channel neumann (singular)", gs, 1,
                     [](Field& p) { neumannWalls(p, 1, 0, 0); }});
    cases.push_back({"channel inhomogeneous neumann", gs, 1,
                     [](Field& p) { neumannWalls(p, 1, real_t(0.3), real_t(-0.8)); }});
    cases.push_back({"channel dirichlet values", gs, 1, [](Field& p) {
                       p.setBC(1, Side::Lo, BC::dirichlet(real_t(0.4)));
                       p.setBC(1, Side::Hi, BC::dirichlet(real_t(-1.1)));
                     }});
    cases.push_back({"channel mixed", gs, 1, [](Field& p) {
                       p.setBC(1, Side::Lo, BC::neumann(real_t(0.2)));
                       p.setBC(1, Side::Hi, BC::dirichlet(real_t(0.5)));
                     }});
  }
  // Odd FFT sizes, stretched periodic y: cyclic tridiagonal.
  cases.push_back({"cyclic stretched y", GridSpec{periodicAxis(15, L), tanhAxis(10, true), periodicAxis(9, L)},
                   1, noWalls});
  // Triply periodic uniform: line direction y, cyclic and uniform.
  cases.push_back({"triply periodic", GridSpec{periodicAxis(8, L), periodicAxis(6, L), periodicAxis(10, L)},
                   1, noWalls});
  // Two cells along the line direction (both neighbours are the same cell).
  cases.push_back({"periodic n_t = 2", GridSpec{periodicAxis(8, L), periodicAxis(2, L), periodicAxis(6, L)},
                   1, noWalls});
  // 2-D periodic, one z cell: line direction z, nT = 1.
  cases.push_back({"2-D periodic", GridSpec{periodicAxis(16, L), periodicAxis(12, L), periodicAxis(1, L / 16)},
                   2, noWalls});
  // 2-D channel, one z cell: 1-D FFT along x.
  cases.push_back({"2-D channel", GridSpec{periodicAxis(16, L), tanhAxis(10, false), periodicAxis(1, 0.1)}, 1,
                   [](Field& p) { neumannWalls(p, 1, 0, 0); }});
  // Walls along x: line direction x.
  cases.push_back({"x walls", GridSpec{tanhAxis(10, false), periodicAxis(8, L), periodicAxis(6, L)}, 0,
                   [](Field& p) { p.setBC(0, BC::dirichlet(0)); }});
  for (const Case& c : cases) compareWithPcg(c);
}

TEST(FftSolver, NeedsTwoPeriodicUniformDirections) {
  const double L = 1;
  const Grid cavity(GridSpec{{8, 0.0, L, {}, false}, {8, 0.0, L, {}, false}, periodicAxis(1, 0.1)});
  EXPECT_FALSE(FftSolver::supports(cavity));
  EXPECT_THROW(FftSolver{cavity}, std::invalid_argument);
  const Grid stretchedX(GridSpec{tanhAxis(8, true), tanhAxis(8, false), periodicAxis(4, L)});
  EXPECT_FALSE(FftSolver::supports(stretchedX));
  const Grid channel(GridSpec{periodicAxis(8, L), tanhAxis(8, false), periodicAxis(4, L)});
  EXPECT_TRUE(FftSolver::supports(channel));
  // Many cells over a long periodic box: face round-off must not count as stretching.
  const Grid fine(GridSpec{periodicAxis(1024, 8 * kPi), tanhAxis(8, false), periodicAxis(768, 3 * kPi)});
  EXPECT_TRUE(FftSolver::supports(fine));

  EXPECT_STREQ(makePoissonSolver(PoissonType::Auto, cavity)->name(), "pcg");
  EXPECT_STREQ(makePoissonSolver(PoissonType::Auto, channel)->name(), "fft");
  EXPECT_EQ(poissonTypeFromString("fft"), PoissonType::FFT);
  EXPECT_EQ(poissonTypeFromString("auto"), PoissonType::Auto);
  EXPECT_STREQ(toString(PoissonType::FFT), "fft");
}

// Repeated solves reuse the line coefficients; changing the BC types rebuilds them.
TEST(FftSolver, RebuildsLinesWhenBcTypesChange) {
  const Grid g(GridSpec{periodicAxis(8, 1), tanhAxis(8, false), periodicAxis(4, 1)});
  FftSolver fft(g);
  Field rhs(g, "rhs", Loc::Cell), p(g, "p", Loc::Cell);
  const Range3 r = g.cells();
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) rhs(i, j, k) = real_t(hash(i, j, k));
  for (int rep = 0; rep < 2; ++rep) {
    p.setBC(1, BC::neumann(0));
    PoissonStats s = fft.solve(p, rhs);
    EXPECT_TRUE(s.singular);
    EXPECT_LT(s.residual, (kDouble ? 1e-11 : 1e-3) * s.residual0);
    p.setBC(1, BC::dirichlet(0));
    s = fft.solve(p, rhs);
    EXPECT_FALSE(s.singular);
    EXPECT_LT(s.residual, (kDouble ? 1e-11 : 1e-3) * s.residual0);
  }
}
