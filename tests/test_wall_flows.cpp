// Wall-bounded flows through the Config-driven Simulation: laminar channel
// (exact start-up Poiseuille solution, uniform and tanh-stretched walls) and
// the lid-driven cavity against Ghia, Ghia & Shin (1982); run outputs (VTK,
// profiles, steady-state stop).

#include "app/Simulation.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace dns;
namespace fs = std::filesystem;

namespace {

const bool kDouble = sizeof(real_t) == 8;

void run(Simulation& sim) {
  while (!sim.finished()) sim.step();
}

// Channel y in [-1, 1], nu t / h^2 = 0.1: start-up boundary layers still present.
Config channel(int ny, bool stretched) {
  Config c = Config::fromString(R"(
case = poiseuille
nx = 2
nz = 1
lx = 1
lz = 1
y0 = -1
ly = 2
periodic_y = false
beta_y = 2
nu = 0.1
cfl_viscous = 2
t_end = 1
)");
  c.set("ny", std::to_string(ny));
  c.set("stretch_y", stretched ? "tanh" : "uniform");
  return c;
}

double order(double coarse, double fine) { return std::log2(coarse / fine); }

struct Ghia {
  std::vector<double> coord, value;
};

// Column `re<Re>` of data/ghia1982_<name>.csv.
Ghia readGhia(const std::string& name, int re) {
  std::ifstream in(std::string(DNS_SOURCE_DIR) + "/data/ghia1982_" + name + ".csv");
  EXPECT_TRUE(in.good()) << "missing Ghia data " << name;
  std::string line;
  int col = -1;
  Ghia g;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> cells;
    std::stringstream s(line);
    for (std::string c; std::getline(s, c, ',');) cells.push_back(c);
    if (col < 0) {
      col = int(std::find(cells.begin(), cells.end(), "re" + std::to_string(re)) - cells.begin());
      EXPECT_LT(col, int(cells.size()));
      continue;
    }
    g.coord.push_back(std::stod(cells[0]));
    g.value.push_back(std::stod(cells[col]));
  }
  return g;
}

// Linear interpolation of a profile (increasing coordinates) at x.
double interp(const LineProfile& p, double x) {
  const auto it = std::upper_bound(p.coord.begin(), p.coord.end(), x);
  if (it == p.coord.begin()) return p.value.front();
  if (it == p.coord.end()) return p.value.back();
  const std::size_t m = it - p.coord.begin();
  const double w = (x - p.coord[m - 1]) / (p.coord[m] - p.coord[m - 1]);
  return (1 - w) * p.value[m - 1] + w * p.value[m];
}

double maxDeviation(const LineProfile& p, const Ghia& g) {
  double e = 0;
  for (std::size_t m = 0; m < g.coord.size(); ++m)
    e = std::max(e, std::abs(interp(p, g.coord[m]) - g.value[m]));
  return e;
}

} // namespace

// Second order on uniform and tanh-stretched walls; the flow stays unidirectional.
TEST(Poiseuille, StartUpConvergesSecondOrder) {
  for (bool stretched : {false, true}) {
    std::vector<double> l2, mx;
    for (int ny : {16, 32, 64}) {
      Simulation sim(channel(ny, stretched));
      run(sim);
      const VelocityErrors e = sim.errors();
      l2.push_back(e.l2);
      mx.push_back(e.max);
      // v and w stay zero: the forced flow is exactly parallel.
      for (int d = 1; d < 3; ++d) {
        const Field& f = *sim.velocity()[d];
        double m = 0;
        const Range3 r = f.active();
        for (int k = r.k0; k < r.k1; ++k)
          for (int j = r.j0; j < r.j1; ++j)
            for (int i = r.i0; i < r.i1; ++i) m = std::max(m, std::abs(double(f(i, j, k))));
        EXPECT_LT(m, 1e-12);
      }
    }
    std::printf("  poiseuille %-8s L2 %.2e %.2e %.2e (order %.2f %.2f)  max %.2e %.2e %.2e (order %.2f %.2f)\n",
                stretched ? "tanh" : "uniform", l2[0], l2[1], l2[2], order(l2[0], l2[1]),
                order(l2[1], l2[2]), mx[0], mx[1], mx[2], order(mx[0], mx[1]), order(mx[1], mx[2]));
    if (!kDouble) continue;
    EXPECT_GT(order(l2[1], l2[2]), 1.85);
    EXPECT_GT(order(mx[1], mx[2]), 1.85);
    EXPECT_LT(mx[2], 1e-3);
  }
}

// Started on the parabola, the run stays within the O(h^2) discrete steady error.
TEST(Poiseuille, SteadyParabolaIsKept) {
  Config c = channel(32, true);
  c.set("from_rest", "false");
  Simulation sim(c);
  const VelocityErrors e0 = sim.errors();
  run(sim);
  const VelocityErrors e1 = sim.errors();
  std::printf("  poiseuille steady start: max error %.2e -> %.2e\n", e0.max, e1.max);
  EXPECT_LT(e0.max, kDouble ? 1e-12 : 1e-6);
  EXPECT_LT(e1.max, kDouble ? 3e-3 : 4e-3);
}

// Re = 100 on a coarse uniform grid, run to steady state.
TEST(Cavity, Re100MatchesGhia) {
  Config c = Config::fromString(R"(
case = cavity
nx = 32
ny = 32
nz = 1
lx = 1
ly = 1
lz = 0.1
periodic_x = false
periodic_y = false
nu = 0.01
cfl_viscous = 2
poisson_rtol = 1e-6
t_end = 100
stats_every = 50
steady_tol = 1e-4
)");
  if (!kDouble) c.set("poisson_rtol", "1e-4");
  Simulation sim(c);
  sim.run(nullptr);
  EXPECT_TRUE(sim.steady());

  const double centre[3] = {0.5, 0.5, 0.05};
  const LineProfile u = lineProfile(*sim.velocity()[0], 1, centre);
  const LineProfile v = lineProfile(*sim.velocity()[1], 0, centre);
  // Wall and lid values come from the BCs.
  EXPECT_NEAR(u.value.front(), 0, 1e-12);
  EXPECT_NEAR(u.value.back(), 1, 1e-6);
  const double du = maxDeviation(u, readGhia("u", 100)), dv = maxDeviation(v, readGhia("v", 100));
  std::printf("  cavity Re 100, 32^2: t %.1f, max |u - Ghia| %.4f, max |v - Ghia| %.4f\n",
              double(sim.time()), du, dv);
  EXPECT_LT(du, 0.02);
  EXPECT_LT(dv, 0.03);
}

TEST(Simulation, WritesVtkSeriesAndProfiles) {
  const fs::path dir = fs::temp_directory_path() / "dns_test_wall_output";
  fs::remove_all(dir);
  Config c = Config::fromString(R"(
case = cavity
nx = 8
ny = 8
nz = 1
lz = 0.1
lx = 1
ly = 1
periodic_x = false
periodic_y = false
nu = 0.01
t_end = 10
max_steps = 5
vtk_every = 2
)");
  c.set("vtk_prefix", (dir / "cav").string());
  c.set("profiles_file", (dir / "profiles.csv").string());
  Simulation sim(c);
  sim.run(nullptr);

  for (const char* f : {"cav_000000.vtr", "cav_000002.vtr", "cav_000004.vtr", "cav_000005.vtr"})
    EXPECT_TRUE(fs::exists(dir / f)) << f;
  std::ifstream pvd(dir / "cav.pvd");
  std::stringstream s;
  s << pvd.rdbuf();
  int n = 0;
  for (std::size_t at = 0; (at = s.str().find("<DataSet", at)) != std::string::npos; ++at) ++n;
  EXPECT_EQ(n, 4);

  // Lines along x and y (z has one cell): u, v, w, p each.
  std::ifstream prof(dir / "profiles.csv");
  std::string line;
  std::getline(prof, line);
  EXPECT_EQ(line, "axis,field,coord,value");
  int rows[2][4] = {};
  const char* names[4] = {"u", "v", "w", "p"};
  while (std::getline(prof, line)) {
    const int a = line[0] - 'x';
    ASSERT_TRUE(a == 0 || a == 1) << line;
    for (int f = 0; f < 4; ++f)
      if (line.compare(2, std::strlen(names[f]) + 1, std::string(names[f]) + ",") == 0) ++rows[a][f];
  }
  for (int a = 0; a < 2; ++a)
    for (int f = 0; f < 4; ++f) EXPECT_GT(rows[a][f], 7) << a << " " << names[f];
  fs::remove_all(dir);
}

TEST(Simulation, SteadyToleranceStopsRun) {
  Config c = channel(16, false);
  c.set("from_rest", "false");
  c.set("t_end", "1000");
  c.set("stats_every", "100");
  c.set("steady_tol", "1e-3");
  Simulation sim(c);
  sim.run(nullptr);
  EXPECT_TRUE(sim.steady());
  EXPECT_LT(sim.time(), sim.tEnd());
}

TEST(FlowCases, WallCasesNeedWalls) {
  Config c = channel(16, false);
  c.set("periodic_y", "true");
  EXPECT_THROW(Simulation{c}, std::invalid_argument);
  Config d = channel(16, false);
  d.set("nu", "0");
  EXPECT_THROW(Simulation{d}, std::invalid_argument);
  Config e = Config::fromString("case = cavity\nnx = 8\nny = 8\nnz = 1\nperiodic_x = false\nt_end = 1\n");
  EXPECT_THROW(Simulation{e}, std::invalid_argument); // y periodic
}
