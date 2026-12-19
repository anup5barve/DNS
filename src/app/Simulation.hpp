#pragma once
// One run assembled from a Config: grid, velocity and pressure fields with
// their BCs, the flow case (initial condition, exact solution), the
// fractional-step solver, the RK integrator and statistics output.
//
// Input keys [defaults]; {d} is x, y or z:
//   case                    cases/FlowCase.hpp, with its parameters
//   n{d} [32]  {d}0 [0]  l{d} [2*pi]  periodic_{d} [true]
//   stretch_{d} [uniform]   uniform | tanh | geometric (mesh/Stretching.hpp)
//   cluster_{d} [both]  beta_{d} [2]  ratio_{d} [1.05]
//   nu [0]  advection [central2]  poisson [auto]: pcg | fft | auto (fft if two
//   directions are periodic + uniform)  poisson_rtol  poisson_max_iter (pcg only)
//   time_scheme [rk3]  cfl [0.5]  cfl_viscous [1]  dt [0: from the cfl limits]
//   t_end (required)  max_steps [no limit]
//   steady_tol [0: off]     stop once max|du/dt| < steady_tol, measured as
//                           max|u - u_prev| / (t - t_prev) between stats rows
//   print_every [10]  stats_every [10]  stats_file [none]  summary_file [none]
//                           summary also has wall_steps (s, step loop) and
//                           time_per_step (s, steps after the first)
//   vtk_prefix [none]       VTK output <prefix>_<step>.vtr + <prefix>.pvd
//                           (io/VtkWriter.hpp): first and last step, and every
//   vtk_every [0]           vtk_every steps if > 0
//   profiles_file [none]    CSV (axis,field,coord,value) of u, v, w, p along the
//                           lines through the domain centre (stats/lineProfile),
//                           written at the end
//
// Long runs (restart files, io/Restart.hpp):
//   restart_from [none]     continue from this restart file instead of the
//                           initial condition (t, step count, u, v, w, p and the
//                           plane averages); grid and precision must match.
//                           stats_file is then appended to, the .pvd extended.
//   restart_file [none]     written every restart_every [0: off] steps and at the
//   restart_every [0]       end of the run (also when stopped early)
//   wall_time_limit [0]     seconds (0: off) after start-up at which the run
//                           stops cleanly (restart written; run() returns, and
//                           stoppedEarly() is true). Also stops on requestStop()
//                           (main.cpp: SIGUSR1 / SIGTERM).
// Plane (x-z) and time averages, for channels (stats/PlaneAverages.hpp):
//   plane_avg_prefix [none] writes <prefix>_cells.csv / _faces.csv with every
//                           restart and at the end
//   plane_avg_every [0]     sample every this many steps (0: off) once
//   plane_avg_start [0]     t >= plane_avg_start. Restarted averages that began
//                           before plane_avg_start are discarded (moving the
//                           start later resets them).
// Channel cases (FlowCase::isChannel) add ub, tau_lo, tau_hi, re_tau (bulk
// velocity, plane-mean wall shear, sqrt(mean tau) h / nu) to stats rows and log.
//
// Non-periodic sides are no-slip walls moving with the case's wall velocity;
// the case's body force drives the flow. The initial velocity is the case's
// field sampled at the faces, then projected (removes the O(h^2) discrete
// divergence on stretched grids); p starts at zero.
//
// Time steps: fixed `dt` if > 0, else min of the convective (cfl) and viscous
// (cfl_viscous) limits of time/StableDt.hpp; the last step is shortened to
// land on t_end exactly.

#include "cases/FlowCase.hpp"
#include "fields/FieldRegistry.hpp"
#include "io/Config.hpp"
#include "io/VtkWriter.hpp"
#include "solver/FractionalStep.hpp"
#include "stats/PlaneAverages.hpp"
#include "stats/Statistics.hpp"
#include "time/StableDt.hpp"
#include "time/TimeIntegrator.hpp"

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>

namespace dns {

GridSpec gridSpecFromConfig(const Config& cfg);

// Asks every running Simulation::run() to stop after the current step (and
// write its restart file). Async-signal-safe: call it from a signal handler.
void requestStop();
bool stopRequested();
void clearStopRequest();

class Simulation {
public:
  explicit Simulation(const Config& cfg);
  Simulation(const Simulation&) = delete;
  Simulation& operator=(const Simulation&) = delete;

  const Grid& grid() const { return grid_; }
  FieldRegistry& fields() { return fields_; }
  FractionalStep& flow() { return *flow_; }
  const FlowCase& flowCase() const { return *case_; }
  const Field* const* velocity() const { return vel_; }
  TimeScheme timeScheme() const { return rk_.scheme(); }
  real_t nu() const { return flowOpt_.nu; }

  real_t time() const { return t_; }
  int steps() const { return steps_; }
  real_t tEnd() const { return tEnd_; }
  bool finished() const; // t_end, max_steps, steady state or a stop reached
  bool steady() const { return steady_; }
  // run() ended on wall_time_limit or requestStop() before t_end / max_steps.
  bool stoppedEarly() const { return stopped_; }
  bool restarted() const { return restarted_; }

  // max|du/dt| since the previous call (first call: infinity), and marks the
  // run steady if below steady_tol. Velocity ghosts must be filled.
  real_t checkSteady();

  real_t nextDt() const; // dt of the next step
  void step(real_t dt);
  void step() { step(nextDt()); }

  GlobalStats statistics();
  // Errors against the exact solution at time(); throws std::logic_error if
  // the case has none.
  VelocityErrors errors() const;

  // Snapshot of the velocity (cell averages) and every cell-centred field.
  void writeVtk(const std::string& path);
  // Centreline profiles, see profiles_file.
  void writeProfiles(const std::string& path);

  // Checkpoint of the current state (io/Restart.hpp). Throws if the solution
  // is not finite, so a blown-up run never replaces a good checkpoint.
  void writeRestart(const std::string& path);

  // Plane averages (null unless plane_avg_every > 0).
  PlaneAverages* planeAverages() { return avg_.get(); }
  // Bulk velocity and wall shear; needs a y-walled grid.
  ChannelMonitor channelMonitor() const;

  // Steps until finished(), logging to `log` (null: silent) and writing
  // stats_file / summary_file / VTK / profiles. Throws std::runtime_error if
  // the run blows up.
  void run(std::FILE* log = stdout);

private:
  void writeStatsRow(std::FILE* f, real_t dt);
  void writeVtkStep();
  void writeCheckpoint(); // restart_file + plane averages, if configured

  Grid grid_;
  FieldRegistry fields_;
  FlowOptions flowOpt_;
  DtOptions dtOpt_;
  std::unique_ptr<FlowCase> case_;
  std::unique_ptr<FractionalStep> flow_;
  TimeIntegrator rk_;
  Statistics stats_;
  const Field* vel_[3];

  real_t dtFixed_, tEnd_, steadyTol_;
  int maxSteps_, printEvery_, statsEvery_, vtkEvery_;
  std::string statsFile_, summaryFile_, vtkPrefix_, profilesFile_;
  std::unique_ptr<PvdWriter> pvd_;
  real_t t_ = 0;
  int steps_ = 0;

  std::string restartFile_, avgPrefix_, startNote_;
  int restartEvery_ = 0, avgEvery_ = 0;
  double avgStart_ = 0, wallLimit_ = 0;
  std::unique_ptr<PlaneAverages> avg_;
  bool restarted_ = false, stopped_ = false;
  std::chrono::steady_clock::time_point wallStart_;

  std::unique_ptr<Field> prev_[3]; // velocity at the last checkSteady()
  real_t tPrev_ = 0, rate_ = 0;
  bool steady_ = false;
};

} // namespace dns
