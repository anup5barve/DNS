// Turbulent channel support: the initial condition (kernel vs host formula,
// mean profile, fluctuation level, divergence), plane/time averages on a
// manufactured field, the wall-shear monitor, restart files (bitwise
// continuation) and clean stops (requestStop, wall_time_limit).

#include "app/Simulation.hpp"
#include "io/Restart.hpp"
#include "stats/PlaneAverages.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace dns;
namespace fs = std::filesystem;

namespace {

const double kPi = 3.14159265358979323846;
const double kTol = sizeof(real_t) == 8 ? 1e-12 : 2e-5;

fs::path tempDir(const std::string& name) {
  const fs::path d = fs::temp_directory_path() / ("dns_test_channel_" + name);
  fs::remove_all(d);
  fs::create_directories(d);
  return d;
}

Config channelConfig() {
  return Config::fromString(R"(
case = turbulent_channel
nx = 16
ny = 24
nz = 12
lx = 2*pi
lz = pi
y0 = -1
ly = 2
periodic_y = false
stretch_y = tanh
beta_y = 2
nu = 0.0055555555555555555
perturbation = 1
t_end = 100
print_every = 0
stats_every = 1
)");
}

double reichardt(double yPlus) {
  return std::log(1 + 0.41 * yPlus) / 0.41 +
         7.8 * (1 - std::exp(-yPlus / 11) - yPlus / 11 * std::exp(-yPlus / 3));
}

// Bitwise comparison of two fields over their whole blocks.
int countDifferences(const Field& a, const Field& b) {
  std::vector<real_t> x(std::size_t(a.size())), y(std::size_t(b.size()));
  a.copyToHost(x.data());
  b.copyToHost(y.data());
  int n = 0;
  for (std::size_t m = 0; m < x.size(); ++m) n += x[m] != y[m];
  return n;
}

} // namespace

TEST(TurbulentChannel, KernelMatchesHostFormula) {
  const Config cfg = channelConfig();
  Grid grid(gridSpecFromConfig(cfg));
  auto c = makeFlowCase(cfg, grid, 1.0 / 180);
  Field u(grid, "u", Loc::FaceX), v(grid, "v", Loc::FaceY), w(grid, "w", Loc::FaceZ);
  ASSERT_TRUE(c->initialize(u, v, w));
  const Field* vel[3] = {&u, &v, &w};
  const VelocityErrors e = velocityErrors(vel, [&](int d, const double x[3]) {
    return c->velocity(d, x, 0);
  });
  std::printf("  kernel vs host IC: max %.2e\n", e.max);
  EXPECT_LT(e.max, 1e3 * kTol);
  EXPECT_TRUE(c->isChannel());
  EXPECT_NEAR(c->bodyForce()[0], 1.0, 1e-15); // u_tau^2 / h
}

TEST(TurbulentChannel, InitialField) {
  Simulation sim(channelConfig());
  const Grid& g = sim.grid();
  EXPECT_LT(double(sim.flow().divergenceNorm()), sizeof(real_t) == 8 ? 1e-10 : 1e-3);

  PlaneAverages avg(g);
  sim.flow().p().fillGhosts();
  avg.sample(*sim.velocity()[0], *sim.velocity()[1], *sim.velocity()[2], sim.flow().p(), 0);
  // The waves have zero plane means and the projection keeps plane means of u,
  // so U is Reichardt's profile at the cell centres.
  double errU = 0, ke = 0;
  for (int j = 0; j < g.ny(); ++j) {
    const double yc = g.y().xc(j), yPlus = (1 - std::abs(yc)) * 180;
    errU = std::max(errU, std::abs(avg.mean(PlaneAverages::U, j) - reichardt(yPlus)));
    const double Um = avg.mean(PlaneAverages::U, j), Wm = avg.mean(PlaneAverages::W, j);
    const double Vc = 0.5 * (avg.mean(PlaneAverages::V, j) + avg.mean(PlaneAverages::V, j + 1));
    ke += g.y().dx(j) * (avg.mean(PlaneAverages::UU, j) - Um * Um + avg.mean(PlaneAverages::WW, j) -
                         Wm * Wm + avg.mean(PlaneAverages::VVC, j) - Vc * Vc);
  }
  const double rms = std::sqrt(ke / (3 * g.y().length()));
  std::printf("  mean profile error %.2e, fluctuation rms %.3f (target 1)\n", errU, rms);
  EXPECT_LT(errU, 1e3 * kTol);
  EXPECT_NEAR(rms, 1.0, 0.2); // v at centres is a two-point mean, so a bit low
}

TEST(PlaneAverages, ManufacturedMoments) {
  GridSpec gs;
  gs.x = {8, 0.0, 2.0, {}, true};
  gs.y.n = 6;
  gs.y.x0 = -1;
  gs.y.x1 = 1;
  gs.y.stretch.type = StretchType::Tanh;
  gs.z = {4, 0.0, 1.0, {}, true};
  Grid g(gs);
  Field u(g, "u", Loc::FaceX), v(g, "v", Loc::FaceY), w(g, "w", Loc::FaceZ), p(g, "p", Loc::Cell);
  const double Lx = 2, Lz = 1, C = 0.25, D = 0.1, E = 0.7, F = 0.3;
  const auto a = [](double y) { return 1 - y * y; };
  const auto B = [](double y) { return 0.2 * (1 - y * y) + 0.05 * y; };

  PlaneAverages avg(g);
  for (int s = 0; s < 2; ++s) {
    const double A = s == 0 ? 0.3 : 0.6;
    for (Field* f : {&u, &v, &w, &p}) {
      const Range3 r = f->all();
      for (int k = r.k0; k < r.k1; ++k)
        for (int j = r.j0; j < r.j1; ++j)
          for (int i = r.i0; i < r.i1; ++i) {
            const double x = f->coord(0, i), y = f->coord(1, j), z = f->coord(2, k);
            double val;
            if (f == &u) val = a(y) + A * std::cos(2 * kPi * x / Lx);
            else if (f == &v) val = B(y) * std::cos(2 * kPi * x / Lx);
            else if (f == &w) val = C * std::cos(2 * kPi * z / Lz) + D;
            else val = E * std::cos(2 * kPi * z / Lz) + F * y;
            (*f)(i, j, k) = real_t(val);
          }
    }
    avg.sample(u, v, w, p, s);
  }
  EXPECT_EQ(avg.samples(), 2);
  const double AA = 0.5 * (0.3 * 0.3 + 0.6 * 0.6) / 2;       // mean over samples of A^2/2
  const double Am = 0.45;                                    // mean A
  const double cx = std::cos(kPi / 8);                       // two-point mean of a cosine
  double err = 0;
  const auto check = [&](double got, double want) { err = std::max(err, std::abs(got - want)); };
  for (int j = 0; j < g.ny(); ++j) {
    const double yc = g.y().xc(j);
    const double Bc = 0.5 * (B(g.y().xf(j)) + B(g.y().xf(j + 1)));
    const double U = avg.mean(PlaneAverages::U, j);
    check(U, a(yc));
    check(avg.mean(PlaneAverages::UU, j) - U * U, AA);
    check(avg.mean(PlaneAverages::W, j), D);
    check(avg.mean(PlaneAverages::WW, j) - D * D, C * C / 2);
    check(avg.mean(PlaneAverages::P, j), F * yc);
    check(avg.mean(PlaneAverages::PP, j) - F * yc * F * yc, E * E / 2);
    check(avg.mean(PlaneAverages::UV, j), Am * cx * Bc / 2);
    check(avg.mean(PlaneAverages::UW, j), U * D); // x and z fluctuations uncorrelated
    check(avg.mean(PlaneAverages::VW, j), 0);
    check(avg.mean(PlaneAverages::VVC, j), Bc * Bc / 2);
  }
  for (int j = 0; j <= g.ny(); ++j) {
    check(avg.mean(PlaneAverages::V, j), 0);
    check(avg.mean(PlaneAverages::VV, j), B(g.y().xf(j)) * B(g.y().xf(j)) / 2);
  }
  std::printf("  manufactured moments: max error %.2e\n", err);
  EXPECT_LT(err, kTol);

  // CSV output: central moments; flatness of a pure cosine is 3/2 (one sample).
  PlaneAverages one(g);
  one.sample(u, v, w, p, 0);
  const fs::path dir = tempDir("avg");
  one.write((dir / "avg").string(), 1e-3);
  std::ifstream in(dir / "avg_cells.csv");
  std::string line, header;
  while (std::getline(in, line) && line[0] == '#') {}
  header = line;
  ASSERT_TRUE(std::getline(in, line));
  std::vector<double> cols;
  std::stringstream ss(line);
  for (std::string c; std::getline(ss, c, ',');) cols.push_back(std::stod(c));
  ASSERT_EQ(cols.size(), 14u) << header;
  EXPECT_NEAR(cols[5], 0.6 * 0.6 / 2, kTol);  // uu
  EXPECT_NEAR(cols[12], 0.0, 1e3 * kTol);     // u_skew
  EXPECT_NEAR(cols[13], 1.5, 1e3 * kTol);     // u_flat

  // save / load
  std::FILE* f = std::fopen((dir / "avg.bin").string().c_str(), "wb");
  avg.save(f);
  std::fclose(f);
  PlaneAverages back(g);
  f = std::fopen((dir / "avg.bin").string().c_str(), "rb");
  back.load(f);
  std::fclose(f);
  EXPECT_EQ(back.samples(), 2);
  EXPECT_EQ(back.mean(PlaneAverages::UV, 2), avg.mean(PlaneAverages::UV, 2));
  fs::remove_all(dir);
}

TEST(ChannelMonitor, LaminarPoiseuille) {
  Config c = Config::fromString(R"(
case = poiseuille
from_rest = false
u0 = 1
nx = 4
ny = 32
nz = 2
lx = 1
lz = 1
y0 = -1
ly = 2
periodic_y = false
stretch_y = tanh
nu = 0.01
t_end = 1
)");
  Simulation sim(c);
  const ChannelMonitor m = sim.channelMonitor();
  std::printf("  Poiseuille: tau %.10f %.10f (exact 0.02), bulk %.6f (2/3)\n", m.tauLo, m.tauHi,
              m.bulk);
  EXPECT_NEAR(m.tauLo, 0.02, 1e3 * kTol * 0.02); // exact for a parabola
  EXPECT_NEAR(m.tauHi, 0.02, 1e3 * kTol * 0.02);
  EXPECT_NEAR(m.bulk, 2.0 / 3.0, 2e-3);         // midpoint rule, O(dy^2)
}

TEST(Restart, ContinuesBitwise) {
  const fs::path dir = tempDir("restart");
  const std::string rst = (dir / "run.rst").string(), stats = (dir / "stats.csv").string();
  Config base = channelConfig();
  base.set("plane_avg_every", "1");

  Config full = base;
  full.set("max_steps", "6");
  Simulation a(full);
  a.run(nullptr);

  Config first = base;
  first.set("max_steps", "3");
  first.set("restart_file", rst);
  first.set("stats_file", stats);
  {
    Simulation b(first);
    b.run(nullptr);
    EXPECT_FALSE(b.stoppedEarly());
  }
  ASSERT_TRUE(fs::exists(rst));

  Config second = base;
  second.set("max_steps", "6");
  second.set("restart_from", rst);
  second.set("stats_file", stats);
  Simulation c(second);
  EXPECT_TRUE(c.restarted());
  EXPECT_EQ(c.steps(), 3);
  c.run(nullptr);
  EXPECT_EQ(c.steps(), 6);
  EXPECT_EQ(double(c.time()), double(a.time()));
  int diff = 0;
  for (int d = 0; d < 3; ++d) diff += countDifferences(*a.velocity()[d], *c.velocity()[d]);
  diff += countDifferences(a.flow().p(), c.flow().p());
  EXPECT_EQ(diff, 0);
  ASSERT_NE(c.planeAverages(), nullptr);
  EXPECT_EQ(c.planeAverages()->samples(), 6);
  EXPECT_EQ(c.planeAverages()->mean(PlaneAverages::UV, 5),
            a.planeAverages()->mean(PlaneAverages::UV, 5));

  // Appended stats: one header, steps 0..6.
  std::ifstream in(stats);
  std::string line;
  int headers = 0, rows = 0;
  while (std::getline(in, line)) (line.rfind("step,", 0) == 0 ? headers : rows)++;
  EXPECT_EQ(headers, 1);
  EXPECT_EQ(rows, 7);

  // Another grid is refused.
  Config wrong = second;
  wrong.set("ny", "20");
  EXPECT_THROW(Simulation bad(wrong), std::runtime_error);
  fs::remove_all(dir);
}

TEST(Restart, StopsCleanly) {
  const fs::path dir = tempDir("stop");
  const std::string rst = (dir / "run.rst").string();
  Config c = channelConfig();
  c.set("restart_file", rst);

  requestStop();
  {
    Simulation sim(c);
    sim.run(nullptr);
    EXPECT_TRUE(sim.stoppedEarly());
    EXPECT_EQ(sim.steps(), 1);
  }
  clearStopRequest();
  EXPECT_TRUE(fs::exists(rst));

  fs::remove(rst);
  c.set("wall_time_limit", "1e-9");
  {
    Simulation sim(c);
    sim.run(nullptr);
    EXPECT_TRUE(sim.stoppedEarly());
    EXPECT_EQ(sim.steps(), 1);
  }
  EXPECT_TRUE(fs::exists(rst));

  // Continue to the end: completes without stopping early.
  Config more = channelConfig();
  more.set("restart_from", rst);
  more.set("max_steps", "3");
  Simulation sim(more);
  sim.run(nullptr);
  EXPECT_FALSE(sim.stoppedEarly());
  EXPECT_EQ(sim.steps(), 3);
  fs::remove_all(dir);
}
