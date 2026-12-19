// Physics validation against exact Navier-Stokes solutions (Taylor-Green 2-D,
// ABC 3-D) and the discrete energy budget (Taylor-Green 3-D), through the
// Config-driven Simulation used by the dns executable.

#include "app/Simulation.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dns;

namespace {

constexpr double kPi = 3.14159265358979323846;
const bool kDouble = sizeof(real_t) == 8;

const TimeScheme kTime[] = {TimeScheme::RK2, TimeScheme::RK3};
const AdvectionScheme kAdv[] = {AdvectionScheme::Central2, AdvectionScheme::Upwind1,
                                AdvectionScheme::QUICK};

std::string num(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.17g", v);
  return b;
}

// Translating 2-D Taylor-Green: advection, diffusion and pressure all active.
Config tg2d(int n, TimeScheme ts, AdvectionScheme adv) {
  Config c = Config::fromString(R"(
case = taylor_green_2d
translate_x = 1
translate_y = 0.5
nz = 1
lz = 0.1
nu = 0.01
t_end = 0.5
)");
  c.set("nx", std::to_string(n));
  c.set("ny", std::to_string(n));
  c.set("time_scheme", toString(ts));
  c.set("advection", toString(adv));
  return c;
}

void run(Simulation& sim) {
  while (!sim.finished()) sim.step();
}

double order(double coarse, double fine) { return std::log2(coarse / fine); }

void printErrors(const char* label, const std::vector<double>& e) {
  std::printf("  %-28s", label);
  for (double v : e) std::printf(" %.2e", v);
  std::printf("  (");
  for (size_t l = 0; l + 1 < e.size(); ++l) std::printf(l ? " %.2f" : "%.2f", order(e[l], e[l + 1]));
  std::printf(")\n");
}

} // namespace

// Sampled on a uniform grid, the initial KE and dissipation are exact: sin^2
// averages to 1/2 discretely, and Taylor-Green modes are eigenvectors of the
// discrete Laplacian with eigenvalue -(2 sin(kh/2)/h)^2 per direction.
TEST(TaylorGreen, InitialStatisticsExactOnUniformGrid) {
  const int n = 16;
  Config c = Config::fromString("case = taylor_green_2d\nnu = 0.1\nt_end = 1\nnz = 1\n");
  c.set("nx", std::to_string(n));
  c.set("ny", std::to_string(n));
  Simulation sim(c);
  const GlobalStats s = sim.statistics();
  const double h = 2 * kPi / n, sigma = std::pow(2 * std::sin(h / 2) / h, 2);
  std::printf("  KE %.15f  eps %.15f (exact discrete %.15f)  div %.1e\n", double(s.kineticEnergy),
              double(s.dissipation), 0.1 * 2 * sigma * 0.5, double(s.divergence));
  const double tol = kDouble ? 1e-13 : 1e-6;
  EXPECT_NEAR(s.kineticEnergy, 0.25, tol);
  EXPECT_NEAR(s.dissipation, 0.1 * 2 * sigma * 0.5, tol);
  EXPECT_NEAR(s.maxVelocity, 1.0, 0.05);
  EXPECT_LT(s.divergence, kDouble ? 1e-12 : 1e-5);

  Config a = Config::fromString("case = abc\nnx = 8\nny = 8\nnz = 8\nt_end = 1\n");
  Simulation abc(a);
  EXPECT_NEAR(abc.statistics().kineticEnergy, 1.5, kDouble ? 1e-13 : 1e-5);
}

// Every direction is treated alike: the flow in the xy, yz and zx planes
// gives the same errors.
TEST(TaylorGreen, PlaneOrientationInvariance) {
  double ref = 0;
  for (const char* plane : {"xy", "yz", "zx"}) {
    Config c = Config::fromString("case = taylor_green_2d\nnu = 0.02\nt_end = 0.5\ncfl = 0.4\n"
                                  "advection = quick\nnx = 16\nny = 16\nnz = 16\n");
    c.set("plane", plane);
    const char* flat = plane[0] == 'x' && plane[1] == 'y' ? "nz" : plane[0] == 'y' ? "nx" : "ny";
    c.set(flat, "1");
    c.set(std::string("l") + flat[1], "0.1");
    Simulation sim(c);
    run(sim);
    const double e = sim.errors().l2;
    std::printf("  plane %s: steps %d  L2 error %.6e\n", plane, sim.steps(), e);
    if (ref == 0) ref = e;
    EXPECT_NEAR(e, ref, (kDouble ? 1e-9 : 1e-4) * ref);
  }
}

// dt ~ h at fixed CFL: observed order min(space, time) = 2 (Upwind1: 1), on
// uniform and stretched (smooth geometric family) periodic grids.
TEST(TaylorGreen, SpatialConvergence) {
  for (const char* mesh : {"uniform", "stretched"})
    for (AdvectionScheme adv : kAdv) {
      std::vector<double> l2, mx;
      for (int n : {16, 32, 64}) {
        Config c = tg2d(n, TimeScheme::RK3, adv);
        c.set("cfl", "0.25");
        c.set("t_end", "0.25");
        if (std::string(mesh) == "stretched")
          for (const char* d : {"x", "y"}) {
            c.set(std::string("stretch_") + d, "geometric");
            c.set(std::string("ratio_") + d, num(std::pow(1.2, 16.0 / n)));
          }
        Simulation sim(c);
        run(sim);
        const VelocityErrors e = sim.errors();
        l2.push_back(e.l2);
        mx.push_back(e.max);
      }
      const std::string label = std::string(mesh) + " " + toString(adv);
      printErrors((label + " L2").c_str(), l2);
      printErrors((label + " max").c_str(), mx);
      const double p = adv == AdvectionScheme::Upwind1 ? 1 : 2;
      if (!kDouble && p == 2) continue; // round-off ~eps/h^2 at the finest level
      EXPECT_GT(order(l2[1], l2[2]), p - 0.15);
      EXPECT_LT(order(l2[1], l2[2]), p + 0.4);
      EXPECT_GT(order(mx[1], mx[2]), p - 0.2);
    }
}

// Fixed grid, dt = t_end/m, error against a fine-dt RK3 run on the same grid:
// only the time error remains.
TEST(TaylorGreen, TemporalConvergence) {
  if (!kDouble) GTEST_SKIP() << "time errors below single-precision round-off";
  for (AdvectionScheme adv : {AdvectionScheme::Central2, AdvectionScheme::QUICK}) {
    Config rc = tg2d(16, TimeScheme::RK3, adv);
    rc.set("dt", num(0.5 / 512));
    rc.set("poisson_rtol", "1e-13");
    Simulation ref(rc);
    run(ref);
    for (TimeScheme ts : kTime) {
      std::vector<double> e;
      for (int m : {8, 16, 32}) {
        Config c = rc;
        c.set("time_scheme", toString(ts));
        c.set("dt", num(0.5 / m));
        Simulation sim(c);
        run(sim);
        EXPECT_EQ(sim.steps(), m);
        e.push_back(velocityDifference(sim.velocity(), ref.velocity()).l2);
      }
      const std::string label = std::string(toString(ts)) + " " + toString(adv);
      printErrors(label.c_str(), e);
      const double p = ts == TimeScheme::RK2 ? 2 : 3;
      EXPECT_GT(order(e[1], e[2]), p - 0.1);
      EXPECT_LT(order(e[1], e[2]), p + 0.3);
    }
  }
}

// ABC flow: exact 3-D solution with all velocity components and directions
// coupled; second order on uniform grids. QUICK converges faster on coarse
// grids (its O(h^3) upwind interpolation error dominates a small O(h^2)
// flux-difference term), so only its lower bound is checked.
TEST(TaylorGreen, AbcFlow3D) {
  for (AdvectionScheme adv : {AdvectionScheme::Central2, AdvectionScheme::QUICK}) {
    std::vector<double> e;
    for (int n : {8, 16}) {
      Config c = Config::fromString("case = abc\nnu = 0.05\nt_end = 0.5\ncfl = 0.25\n");
      for (const char* k : {"nx", "ny", "nz"}) c.set(k, std::to_string(n));
      c.set("advection", toString(adv));
      Simulation sim(c);
      run(sim);
      e.push_back(sim.errors().l2);
    }
    printErrors((std::string("abc ") + toString(adv)).c_str(), e);
    EXPECT_GT(order(e[0], e[1]), 1.8);
    if (adv == AdvectionScheme::Central2) EXPECT_LT(order(e[0], e[1]), 2.3);
  }
}

// 3-D Taylor-Green, central advection on a uniform grid is energy conserving
// (divergence form, discretely solenoidal u), so dKE/dt = -dissipation up to
// the time error. Inviscid: KE is conserved up to the RK3 dissipation,
// |R(i dt w)|^2 = 1 - (dt w)^4/12 + ... per step, so O(dt^3) at fixed time;
// QUICK and Upwind1 dissipate.
TEST(TaylorGreen, EnergyBudget3D) {
  const auto make = [](double nu, AdvectionScheme adv, double dt) {
    Config c = Config::fromString("case = taylor_green_3d\nnx = 16\nny = 16\nnz = 16\nt_end = 1\n");
    c.set("nu", num(nu));
    c.set("advection", toString(adv));
    c.set("dt", num(dt));
    c.set("poisson_rtol", kDouble ? "1e-12" : "1e-6");
    return c;
  };

  // Viscous: KE(T) - KE(0) = -int eps dt (trapezoid, O(dt^2)).
  {
    Simulation sim(make(0.02, AdvectionScheme::Central2, 0.02));
    const double ke0 = sim.statistics().kineticEnergy;
    double eps = sim.statistics().dissipation, integral = 0;
    while (!sim.finished()) {
      const double t0 = sim.time();
      sim.step();
      const double eps1 = sim.statistics().dissipation;
      integral += 0.5 * (eps + eps1) * (sim.time() - t0);
      eps = eps1;
    }
    const double dke = sim.statistics().kineticEnergy - ke0;
    std::printf("  viscous: dKE %.8e  -int eps %.8e  rel. mismatch %.1e\n", dke, -integral,
                std::abs(dke + integral) / integral);
    EXPECT_LT(std::abs(dke + integral) / integral, kDouble ? 1e-4 : 1e-2);
  }

  // Inviscid.
  double drift[2];
  int m = 0;
  for (double dt : {0.04, 0.02}) {
    Simulation sim(make(0, AdvectionScheme::Central2, dt));
    const double ke0 = sim.statistics().kineticEnergy;
    run(sim);
    drift[m++] = std::abs(sim.statistics().kineticEnergy / ke0 - 1);
  }
  std::printf("  inviscid central2: |KE drift| %.2e, %.2e (order %.2f)\n", drift[0], drift[1],
              order(drift[0], drift[1]));
  if (kDouble) {
    EXPECT_LT(drift[0], 1e-5);
    EXPECT_GT(order(drift[0], drift[1]), 2.8);
  }
  for (AdvectionScheme adv : {AdvectionScheme::Upwind1, AdvectionScheme::QUICK}) {
    Simulation sim(make(0, adv, 0.04));
    const double ke0 = sim.statistics().kineticEnergy;
    run(sim);
    const double loss = 1 - sim.statistics().kineticEnergy / ke0;
    std::printf("  inviscid %-8s: KE loss %.2e\n", toString(adv), loss);
    EXPECT_GT(loss, 100 * drift[0]);
  }
}

// The executable's path: run() writes the stats CSV and a summary that the
// Config parser reads back; fixed dt lands on t_end in exactly m steps.
TEST(TaylorGreen, RunWritesOutputs) {
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / "dns_test_taylor_green";
  std::filesystem::remove_all(dir);
  Config c = tg2d(16, TimeScheme::RK3, AdvectionScheme::Central2);
  c.set("dt", num(0.5 / 20));
  c.set("stats_every", "5");
  c.set("stats_file", (dir / "stats.csv").string());
  c.set("summary_file", (dir / "summary.txt").string());
  Simulation sim(c);
  sim.run(nullptr);
  EXPECT_EQ(sim.steps(), 20);
  EXPECT_DOUBLE_EQ(sim.time(), 0.5);

  const Config s = Config::fromFile((dir / "summary.txt").string());
  EXPECT_EQ(s.getString("case"), "taylor_green_2d");
  EXPECT_EQ(s.getInt("steps"), 20);
  EXPECT_NEAR(s.getDouble("err_l2"), sim.errors().l2, 1e-6 * sim.errors().l2);
  EXPECT_NEAR(s.getDouble("ke") / s.getDouble("ke_exact"), 1, 1e-2);

  std::FILE* f = std::fopen((dir / "stats.csv").string().c_str(), "r");
  ASSERT_TRUE(f);
  int lines = 0;
  char buf[512];
  while (std::fgets(buf, sizeof buf, f)) ++lines;
  std::fclose(f);
  EXPECT_EQ(lines, 1 + 1 + 4); // header, step 0, steps 5..20
  std::filesystem::remove_all(dir);
}

TEST(TaylorGreen, InvalidSetups) {
  Config walls = Config::fromString("case = taylor_green_2d\nperiodic_y = false\nt_end = 1\n");
  EXPECT_THROW(Simulation{walls}, std::invalid_argument);
  Config box = Config::fromString("case = abc\nly = 3\nt_end = 1\n");
  EXPECT_THROW(Simulation{box}, std::invalid_argument);
  Config bad = Config::fromString("case = vortex\nt_end = 1\n");
  EXPECT_THROW(Simulation{bad}, std::invalid_argument);
  Config noEnd = Config::fromString("case = abc\n");
  EXPECT_THROW(Simulation{noEnd}, std::invalid_argument);
  // Stretched periodic grid: the sampled field is projected at start.
  Config s = Config::fromString("case = taylor_green_2d\nnx = 16\nny = 16\nnz = 1\nt_end = 1\n"
                                "stretch_x = geometric\nratio_x = 1.2\n");
  Simulation sim(s);
  EXPECT_LT(sim.statistics().divergence, kDouble ? 1e-9 : 1e-4);
}
