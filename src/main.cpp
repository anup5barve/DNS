// dns [input-file] [key=value ...]
//
// Runs one simulation described by a `key = value` input file (io/Config.hpp);
// command-line key=value arguments override it. Keys: app/Simulation.hpp and
// cases/FlowCase.hpp. Examples in inputs/.
//
// SIGUSR1 / SIGTERM make the run stop after the current step and write its
// restart file (Slurm: --signal=B:USR1@<seconds>, see msi/). Exit status: 0 done,
// 1 error, 3 stopped early (wall_time_limit or signal): continue from the
// restart file.

#include "app/Simulation.hpp"
#include "core/Backend.hpp"
#include "core/Memory.hpp"

#include <csignal>
#include <cstdio>
#include <cstring>
#include <exception>

namespace {

void onStopSignal(int) { dns::requestStop(); }

void usage() {
  std::printf("usage: dns [input-file] [key=value ...]\n"
              "  e.g. dns inputs/taylor_green_2d.in advection=quick time_scheme=rk2\n");
}

} // namespace

int main(int argc, char** argv) {
  std::printf("DNS solver v%s\n", DNS_VERSION);
  std::printf("  backend   : %s\n", dns::backendDescription().c_str());
  std::printf("  precision : %s\n", sizeof(dns::real_t) == 8 ? "double" : "float");
  if (argc < 2) {
    usage();
    return 0;
  }

  try {
    dns::Config cfg;
    for (int a = 1; a < argc; ++a) {
      if (!std::strcmp(argv[a], "-h") || !std::strcmp(argv[a], "--help")) {
        usage();
        return 0;
      }
      if (std::strchr(argv[a], '=')) cfg.setArg(argv[a]);
      else if (a == 1) cfg = dns::Config::fromFile(argv[a]);
      else throw std::invalid_argument(std::string("unexpected argument '") + argv[a] + "'");
    }

    std::signal(SIGTERM, onStopSignal);
#ifdef SIGUSR1
    std::signal(SIGUSR1, onStopSignal);
#endif
    dns::Simulation sim(cfg);
    const dns::Grid& g = sim.grid();
    std::printf("  case      : %s  (%d x %d x %d, nu %g)\n", sim.flowCase().name(), g.nx(), g.ny(),
                g.nz(), double(sim.nu()));
    std::printf("  schemes   : %s, %s\n", toString(sim.timeScheme()),
                toString(sim.flow().options().advection));
    const std::string about = sim.flowCase().describe(g);
    if (!about.empty()) std::printf("  flow      : %s\n", about.c_str());
    std::printf("  memory    : %.2f GiB in fields and work arrays (%.1f bytes/cell; FFT library "
                "workspace not included)\n",
                double(dns::mem::bytesInUse()) / (1024.0 * 1024.0 * 1024.0),
                double(dns::mem::bytesInUse()) / double(g.numCells()));
    for (const std::string& k : cfg.unusedKeys())
      std::printf("  warning: unused input key '%s'\n", k.c_str());
    std::fflush(stdout);

    sim.run(stdout);
    if (sim.stoppedEarly()) return 3;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
