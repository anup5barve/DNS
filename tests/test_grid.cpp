#include "mesh/Grid.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dns;

namespace {

// Round-off tolerance for coordinates of magnitude ~scale, in working precision.
double tol(double scale) { return 64.0 * std::numeric_limits<real_t>::epsilon() * scale; }

Stretching uniform() { return {}; }
Stretching tanhS(Cluster c, double beta) { return {StretchType::Tanh, c, beta, 1.0}; }
Stretching geom(Cluster c, double r) { return {StretchType::Geometric, c, 2.0, r}; }

std::string label(const AxisSpec& a) {
  return std::string(toString(a.stretch.type)) + "/" + toString(a.stretch.cluster) +
         " n=" + std::to_string(a.n) + (a.periodic ? " periodic" : " wall");
}

std::vector<AxisSpec> allCases() {
  std::vector<Stretching> st = {uniform(),
                                tanhS(Cluster::Both, 2.5),
                                tanhS(Cluster::Lower, 2.0),
                                tanhS(Cluster::Upper, 2.0),
                                geom(Cluster::Both, 1.1),
                                geom(Cluster::Lower, 1.08),
                                geom(Cluster::Upper, 1.08),
                                geom(Cluster::Lower, 0.93)};
  std::vector<AxisSpec> out;
  for (const auto& s : st)
    for (int n : {1, 2, 7, 32, 33})
      for (bool per : {false, true}) out.push_back({n, -0.5, 1.5, s, per});
  return out;
}

} // namespace

// ---- Stretching ---------------------------------------------------------------

// Kernel functor at namespace scope (gtest TEST bodies cannot hold CUDA lambdas).
struct CellVolume {
  GridView v;
  DNS_INLINE real_t operator()(int i, int j, int k) const { return v.vol(i, j, k); }
};

TEST(Stretching, UniformIsExact) {
  const auto f = stretchedFaces(8, 1.0, 3.0, uniform());
  ASSERT_EQ(f.size(), 9u);
  for (int i = 0; i <= 8; ++i) EXPECT_DOUBLE_EQ(f[i], 1.0 + 0.25 * i);
}

TEST(Stretching, TanhBothIsSymmetric) {
  for (int n : {16, 17, 64, 129})
    for (double beta : {0.5, 2.0, 3.5}) {
      const auto f = stretchedFaces(n, 0.0, 2.0, tanhS(Cluster::Both, beta));
      double err = 0;
      for (int i = 0; i <= n; ++i) err = std::max(err, std::abs((f[i] - 0.0) - (2.0 - f[n - i])));
      EXPECT_LT(err, 1e-14) << "n=" << n << " beta=" << beta;
      if (n % 2 == 0) EXPECT_NEAR(f[n / 2], 1.0, 1e-15);
      // finest at the walls, coarsest in the middle
      EXPECT_LT(f[1] - f[0], f[n / 2 + 1] - f[n / 2]);
    }
}

TEST(Stretching, TanhLowerUpperAreMirrorImages) {
  const int n = 40;
  const auto lo = stretchedFaces(n, 0.0, 1.0, tanhS(Cluster::Lower, 2.2));
  const auto up = stretchedFaces(n, 0.0, 1.0, tanhS(Cluster::Upper, 2.2));
  double err = 0;
  for (int i = 0; i <= n; ++i) err = std::max(err, std::abs(lo[i] - (1.0 - up[n - i])));
  EXPECT_LT(err, 1e-14);
  // widths increase monotonically away from x0
  for (int i = 1; i < n; ++i) EXPECT_GT(lo[i + 1] - lo[i], lo[i] - lo[i - 1]);
}

TEST(Stretching, TanhSmallBetaApproachesUniform) {
  const int n = 20;
  const auto f = stretchedFaces(n, 0.0, 1.0, tanhS(Cluster::Both, 1e-4));
  double err = 0;
  for (int i = 0; i <= n; ++i) err = std::max(err, std::abs(f[i] - double(i) / n));
  EXPECT_LT(err, 1e-8);
}

TEST(Stretching, GeometricRatioAndFirstCell) {
  const int n = 24;
  const double r = 1.07, L = 3.0;
  const auto f = stretchedFaces(n, 0.0, L, geom(Cluster::Lower, r));
  for (int i = 1; i < n; ++i)
    EXPECT_NEAR((f[i + 1] - f[i]) / (f[i] - f[i - 1]), r, 1e-12) << "i=" << i;
  EXPECT_NEAR(f[1] - f[0], L * (r - 1) / (std::pow(r, n) - 1), 1e-14);
}

TEST(Stretching, GeometricBothIsSymmetric) {
  for (int n : {10, 11}) {
    const auto f = stretchedFaces(n, 0.0, 1.0, geom(Cluster::Both, 1.15));
    double err = 0;
    for (int i = 0; i <= n; ++i) err = std::max(err, std::abs(f[i] - (1.0 - f[n - i])));
    EXPECT_LT(err, 1e-14) << "n=" << n;
  }
}

TEST(Stretching, RejectsBadInput) {
  EXPECT_THROW(stretchedFaces(0, 0, 1, uniform()), std::invalid_argument);
  EXPECT_THROW(stretchedFaces(4, 1, 1, uniform()), std::invalid_argument);
  EXPECT_THROW(stretchedFaces(4, 0, 1, tanhS(Cluster::Both, 0.0)), std::invalid_argument);
  EXPECT_THROW(stretchedFaces(4, 0, 1, geom(Cluster::Both, -1.0)), std::invalid_argument);
  EXPECT_THROW(stretchedFaces(64, 0, 1, tanhS(Cluster::Lower, 500.0)), std::invalid_argument);
  EXPECT_THROW(stretchTypeFromString("cosine"), std::invalid_argument);
}

TEST(Stretching, NamesRoundTrip) {
  for (auto t : {StretchType::Uniform, StretchType::Tanh, StretchType::Geometric})
    EXPECT_EQ(stretchTypeFromString(toString(t)), t);
  for (auto c : {Cluster::Both, Cluster::Lower, Cluster::Upper})
    EXPECT_EQ(clusterFromString(toString(c)), c);
  EXPECT_EQ(stretchTypeFromString("TANH"), StretchType::Tanh);
}

// ---- Axis: metric consistency -----------------------------------------------

TEST(Axis, MetricConsistency) {
  const int ng = 3;
  for (const AxisSpec& s : allCases()) {
    SCOPED_TRACE(label(s));
    const Axis a(s, ng);
    const double t = tol(2.0);
    const int n = a.n();

    EXPECT_EQ(double(a.xf(0)), double(real_t(s.x0)));
    EXPECT_EQ(double(a.xf(n)), double(real_t(s.x1)));

    double sumDx = 0, errDx = 0, errXc = 0, errDxf = 0;
    for (int c = -ng; c < n + ng; ++c) {
      ASSERT_GT(a.dx(c), real_t(0)) << "c=" << c;
      errDx = std::max(errDx, std::abs(double(a.dx(c)) - double(a.xf(c + 1) - a.xf(c))));
      errXc = std::max(errXc, std::abs(double(a.xc(c)) - 0.5 * double(a.xf(c) + a.xf(c + 1))));
      if (c >= 0 && c < n) sumDx += a.dx(c);
    }
    for (int f = -ng + 1; f <= n + ng - 1; ++f)
      errDxf = std::max(errDxf, std::abs(double(a.dxf(f)) - double(a.xc(f) - a.xc(f - 1))));
    // outermost faces: dxf is still half the adjacent widths' sum
    for (int f : {-ng, n + ng}) EXPECT_GT(a.dxf(f), real_t(0));

    EXPECT_NEAR(sumDx, a.length(), t);
    EXPECT_LT(errDx, t);
    EXPECT_LT(errXc, t);
    EXPECT_LT(errDxf, t);
    // dxf = (dx(f-1) + dx(f)) / 2
    for (int f = -ng + 1; f <= n + ng - 1; ++f)
      ASSERT_NEAR(a.dxf(f), 0.5 * (a.dx(f - 1) + a.dx(f)), t) << "f=" << f;
    // control volumes of u between the boundary faces tile the domain minus half-cells
    double sumDxf = 0;
    for (int f = 1; f < n; ++f) sumDxf += a.dxf(f);
    EXPECT_NEAR(sumDxf, a.xc(n - 1) - a.xc(0), t);
  }
}

TEST(Axis, GhostWidthsWallMirrorAndPeriodicWrap) {
  const int ng = 3;
  for (const AxisSpec& s : allCases()) {
    SCOPED_TRACE(label(s));
    const Axis a(s, ng);
    const int n = a.n();
    const double t = tol(2.0);
    for (int m = 0; m < ng; ++m) {
      if (s.periodic) {
        EXPECT_NEAR(a.dx(-1 - m), a.dx(((n - 1 - m) % n + n) % n), t);
        EXPECT_NEAR(a.dx(n + m), a.dx(m % n), t);
        EXPECT_NEAR(a.xf(-1 - m), a.xf(n - 1 - m) - a.length(), t);
      } else if (m < n) {
        EXPECT_NEAR(a.dx(-1 - m), a.dx(m), t);
        EXPECT_NEAR(a.dx(n + m), a.dx(n - 1 - m), t);
        EXPECT_NEAR(a.xf(-1 - m) - a.x0(), a.x0() - a.xf(1 + m), t); // mirrored about x0
      }
    }
  }
}

TEST(Axis, TanhSymmetryIncludingGhosts) {
  const int ng = 3;
  for (int n : {16, 17})
    for (bool per : {false, true}) {
      const Axis a({n, 0.0, 2.0, tanhS(Cluster::Both, 3.0), per}, ng);
      const double t = tol(2.0);
      for (int c = -ng; c < n + ng; ++c) {
        ASSERT_NEAR(a.dx(c), a.dx(n - 1 - c), t) << "n=" << n << " c=" << c;
        ASSERT_NEAR(a.xc(c), 2.0 - a.xc(n - 1 - c), t) << "n=" << n << " c=" << c;
      }
      for (int f = -ng; f <= n + ng; ++f) ASSERT_NEAR(a.dxf(f), a.dxf(n - f), t);
    }
}

TEST(Axis, MinMaxDx) {
  const Axis a({32, 0.0, 1.0, tanhS(Cluster::Both, 2.0), false}, 2);
  EXPECT_EQ(a.minDx(), a.dx(0));
  EXPECT_EQ(a.maxDx(), a.dx(16));
  const Axis u({10, 0.0, 1.0, uniform(), true}, 2);
  EXPECT_NEAR(u.minDx(), 0.1, tol(1.0));
  EXPECT_NEAR(u.maxDx(), 0.1, tol(1.0));
}

// ---- Grid ---------------------------------------------------------------------

TEST(Grid, IndependentDirectionsAndVolume) {
  GridSpec gs;
  gs.x = {24, 0.0, 6.0, uniform(), true};
  gs.y = {33, -1.0, 1.0, tanhS(Cluster::Both, 2.2), false};
  gs.z = {12, 0.0, 3.0, geom(Cluster::Lower, 1.1), false};
  const Grid g(gs);

  EXPECT_EQ(g.nx(), 24);
  EXPECT_EQ(g.ny(), 33);
  EXPECT_EQ(g.nz(), 12);
  EXPECT_EQ(g.ng(), kDefaultGhost);
  EXPECT_EQ(g.numCells(), idx_t(24) * 33 * 12);
  EXPECT_TRUE(g.x().periodic());
  EXPECT_FALSE(g.y().periodic());

  // Sum of cell volumes through the backend + device-style view.
  const GridView v = g.view();
  const real_t vol = parallel_sum(g.cells(), CellVolume{v});
  EXPECT_NEAR(vol, g.volume(), 1e3 * tol(g.volume()));

  // View accessors agree with host accessors, ghosts included.
  for (int d = 0; d < 3; ++d) {
    const Axis& a = g.axis(d);
    const AxisView av = d == 0 ? v.x : d == 1 ? v.y : v.z;
    for (int c = -g.ng(); c < a.n() + g.ng(); ++c) {
      ASSERT_EQ(av.dx(c), a.dx(c));
      ASSERT_EQ(av.xc(c), a.xc(c));
    }
    for (int f = -g.ng(); f <= a.n() + g.ng(); ++f) {
      ASSERT_EQ(av.xf(f), a.xf(f));
      ASSERT_EQ(av.dxf(f), a.dxf(f));
    }
  }
}

TEST(Grid, SingleCellPeriodicDirectionFor2D) {
  GridSpec gs;
  gs.x = {16, 0.0, 1.0, uniform(), false};
  gs.y = {16, 0.0, 1.0, uniform(), false};
  gs.z = {1, 0.0, 0.1, uniform(), true};
  const Grid g(gs);
  for (int c = -g.ng(); c < 1 + g.ng(); ++c) EXPECT_NEAR(g.z().dx(c), 0.1, tol(1.0));
}
