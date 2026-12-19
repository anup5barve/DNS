// dns_convergence [key=value ...]
//
// Order-of-accuracy studies against exact Navier-Stokes solutions, for every
// time scheme x advection scheme. Writes one CSV row per run to
// <out>/convergence.csv (plotted by scripts/taylor_green.py).
//
//   space    translating 2-D Taylor-Green (all of advection, diffusion and
//            pressure active), n = 16..max_n at fixed CFL, so dt ~ h and the
//            observed order is min(space, time) = 2 (Upwind1: 1). Uniform and
//            stretched (smooth geometric family, fixed overall ratio) grids.
//   time     same flow on one grid, dt = t_end/m; the error is measured against
//            a reference run (RK3, m = ref_steps) with the same spatial scheme,
//            so only the time error remains: RK2 2, RK3 3.
//   space3d  ABC flow (exact 3-D solution), uniform n = 8..max_n3d at fixed CFL.
//
// Keys: out [output/convergence], studies [space,time,space3d],
//       max_n [128], max_n3d [32], ref_steps [4096].

#include "app/Simulation.hpp"

#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

using namespace dns;

namespace {

const TimeScheme kTime[] = {TimeScheme::RK2, TimeScheme::RK3};
const AdvectionScheme kAdv[] = {AdvectionScheme::Central2, AdvectionScheme::Upwind1,
                                AdvectionScheme::QUICK};

const char* kTgBase = R"(
case = taylor_green_2d
translate_x = 1
translate_y = 0.5
nz = 1
lz = 0.1
nu = 0.01
t_end = 1
poisson_rtol = 1e-12
)";

const char* kAbcBase = R"(
case = abc
nu = 0.05
t_end = 1
poisson_rtol = 1e-12
)";

struct Row {
  std::string study, caseName, mesh;
  TimeScheme time;
  AdvectionScheme adv;
  int n, steps;
  double dt, l2, max, keRel;
};

// Full precision (std::to_string keeps only 6 digits).
std::string num(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.17g", v);
  return b;
}

Config makeConfig(const char* base, TimeScheme ts, AdvectionScheme adv) {
  Config c = Config::fromString(base);
  c.set("time_scheme", toString(ts));
  c.set("advection", toString(adv));
  return c;
}

// Runs to t_end without output; returns the simulation for inspection.
void runQuiet(Simulation& sim) {
  while (!sim.finished()) sim.step();
}

Row exactRow(const std::string& study, const std::string& mesh, Simulation& sim, double dt) {
  const VelocityErrors e = sim.errors();
  const double ke = sim.statistics().kineticEnergy;
  return {study, sim.flowCase().name(), mesh, sim.timeScheme(), sim.flow().options().advection,
          sim.grid().nx(), sim.steps(), dt, e.l2, e.max,
          ke / sim.flowCase().kineticEnergy(sim.time()) - 1};
}

void print(const Row& r) {
  std::printf("  %-7s %-9s %s %-8s n %3d  steps %5d  L2 %.3e  max %.3e  KE %+.2e\n",
              r.study.c_str(), r.mesh.c_str(), toString(r.time), toString(r.adv), r.n, r.steps,
              r.l2, r.max, r.keRel);
  std::fflush(stdout);
}

void spaceStudy(std::vector<Row>& rows, int maxN) {
  for (const char* mesh : {"uniform", "stretched"})
    for (TimeScheme ts : kTime)
      for (AdvectionScheme adv : kAdv)
        for (int n = 16; n <= maxN; n *= 2) {
          Config c = makeConfig(kTgBase, ts, adv);
          c.set("nx", std::to_string(n));
          c.set("ny", std::to_string(n));
          c.set("cfl", "0.25");
          if (std::string(mesh) == "stretched") {
            // Geometric, clustered at both ends (kinks at the seam and middle);
            // per-cell ratio shrinks with n so the mapping is fixed.
            const double r = std::pow(1.2, 16.0 / n);
            c.set("stretch_x", "geometric");
            c.set("ratio_x", num(r));
            c.set("stretch_y", "geometric");
            c.set("ratio_y", num(r));
          }
          Simulation sim(c);
          runQuiet(sim);
          rows.push_back(exactRow("space", mesh, sim, 0));
          print(rows.back());
        }
}

void timeStudy(std::vector<Row>& rows, int refSteps) {
  const int n = 32;
  for (AdvectionScheme adv : kAdv) {
    Config rc = makeConfig(kTgBase, TimeScheme::RK3, adv);
    rc.set("nx", std::to_string(n));
    rc.set("ny", std::to_string(n));
    rc.set("dt", num(1.0 / refSteps));
    Simulation ref(rc);
    runQuiet(ref);

    for (TimeScheme ts : kTime)
      for (int m = 16; m <= 512; m *= 2) {
        Config c = rc;
        c.set("time_scheme", toString(ts));
        c.set("dt", num(1.0 / m));
        Simulation sim(c);
        runQuiet(sim);
        const VelocityErrors e = velocityDifference(sim.velocity(), ref.velocity());
        rows.push_back({"time", sim.flowCase().name(), "uniform", ts, adv, n, sim.steps(),
                        1.0 / m, e.l2, e.max, 0});
        print(rows.back());
      }
  }
}

void space3dStudy(std::vector<Row>& rows, int maxN) {
  for (TimeScheme ts : kTime)
    for (AdvectionScheme adv : kAdv)
      for (int n = 8; n <= maxN; n *= 2) {
        Config c = makeConfig(kAbcBase, ts, adv);
        for (const char* k : {"nx", "ny", "nz"}) c.set(k, std::to_string(n));
        c.set("cfl", "0.25");
        Simulation sim(c);
        runQuiet(sim);
        rows.push_back(exactRow("space3d", "uniform", sim, 0));
        print(rows.back());
      }
}

} // namespace

int main(int argc, char** argv) {
  try {
    Config args;
    for (int a = 1; a < argc; ++a) args.setArg(argv[a]);
    const std::string out = args.getString("out", "output/convergence");
    const std::string studies = args.getString("studies", "space,time,space3d");
    const int maxN = args.getInt("max_n", 128), maxN3d = args.getInt("max_n3d", 32);
    const int refSteps = args.getInt("ref_steps", 4096);
    for (const std::string& k : args.unusedKeys())
      std::printf("warning: unused key '%s'\n", k.c_str());

    std::printf("dns_convergence: backend %s\n", backendDescription().c_str());
    std::vector<Row> rows;
    if (studies.find("space3d") != std::string::npos) space3dStudy(rows, maxN3d);
    if (studies.find("time") != std::string::npos) timeStudy(rows, refSteps);
    // "space" also matches inside "space3d"; look for it as its own item.
    const std::string padded = "," + studies + ",";
    if (padded.find(",space,") != std::string::npos) spaceStudy(rows, maxN);

    std::filesystem::create_directories(out);
    const std::string path = out + "/convergence.csv";
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::fprintf(f, "study,case,mesh,time_scheme,advection,n,steps,dt,err_l2,err_max,ke_rel_err\n");
    for (const Row& r : rows)
      std::fprintf(f, "%s,%s,%s,%s,%s,%d,%d,%.10e,%.8e,%.8e,%.8e\n", r.study.c_str(),
                   r.caseName.c_str(), r.mesh.c_str(), toString(r.time), toString(r.adv), r.n,
                   r.steps, r.dt, r.l2, r.max, r.keRel);
    std::fclose(f);
    std::printf("wrote %s\n", path.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
