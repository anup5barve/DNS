#include "app/Simulation.hpp"

#include "bc/BoundaryConditions.hpp"
#include "io/Restart.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>

namespace dns {

namespace {

volatile std::sig_atomic_t g_stop = 0;

// Creates the parent directory of `path` and opens it for writing ("w") or
// appending ("a").
std::FILE* openOutput(const std::string& path, const char* mode = "w") {
  const std::filesystem::path p(path);
  if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
  std::FILE* f = std::fopen(path.c_str(), mode);
  if (!f) throw std::runtime_error("cannot write '" + path + "'");
  return f;
}

struct FileCloser {
  std::FILE* f;
  ~FileCloser() {
    if (f) std::fclose(f);
  }
};

} // namespace

void requestStop() { g_stop = 1; }
bool stopRequested() { return g_stop != 0; }
void clearStopRequest() { g_stop = 0; }

GridSpec gridSpecFromConfig(const Config& cfg) {
  GridSpec gs;
  AxisSpec* axes[3] = {&gs.x, &gs.y, &gs.z};
  for (int d = 0; d < 3; ++d) {
    const std::string s(1, "xyz"[d]);
    AxisSpec& a = *axes[d];
    a.n = cfg.getInt("n" + s, 32);
    a.x0 = cfg.getDouble(s + "0", 0.0);
    a.x1 = a.x0 + cfg.getDouble("l" + s, 2 * 3.14159265358979323846);
    a.periodic = cfg.getBool("periodic_" + s, true);
    a.stretch.type = stretchTypeFromString(cfg.getString("stretch_" + s, "uniform"));
    a.stretch.cluster = clusterFromString(cfg.getString("cluster_" + s, "both"));
    a.stretch.beta = cfg.getDouble("beta_" + s, a.stretch.beta);
    a.stretch.ratio = cfg.getDouble("ratio_" + s, a.stretch.ratio);
    if (a.n < 1) throw std::invalid_argument("n" + s + " must be >= 1");
  }
  return gs;
}

namespace {

FlowOptions flowOptionsFromConfig(const Config& cfg) {
  FlowOptions o;
  o.nu = real_t(cfg.getDouble("nu", 0.0));
  o.advection = advectionSchemeFromString(cfg.getString("advection", "central2"));
  o.poisson = poissonTypeFromString(cfg.getString("poisson", "auto"));
  o.poissonOptions.rtol = real_t(cfg.getDouble("poisson_rtol", o.poissonOptions.rtol));
  o.poissonOptions.maxIter = cfg.getInt("poisson_max_iter", o.poissonOptions.maxIter);
  if (o.nu < 0) throw std::invalid_argument("nu must be >= 0");
  return o;
}

DtOptions dtOptionsFromConfig(const Config& cfg) {
  DtOptions o;
  o.cfl = real_t(cfg.getDouble("cfl", o.cfl));
  o.viscous = real_t(cfg.getDouble("cfl_viscous", o.viscous));
  return o;
}

} // namespace

Simulation::Simulation(const Config& cfg)
    : grid_(gridSpecFromConfig(cfg)), fields_(grid_), flowOpt_(flowOptionsFromConfig(cfg)),
      dtOpt_(dtOptionsFromConfig(cfg)), rk_(timeSchemeFromString(cfg.getString("time_scheme", "rk3"))),
      stats_(grid_) {
  wallStart_ = std::chrono::steady_clock::now();
  case_ = makeFlowCase(cfg, grid_, flowOpt_.nu);
  const std::array<double, 3> force = case_->bodyForce();
  for (int d = 0; d < 3; ++d) flowOpt_.bodyForce[d] = real_t(force[d]);
  dtFixed_ = real_t(cfg.getDouble("dt", 0.0));
  steadyTol_ = real_t(cfg.getDouble("steady_tol", 0.0));
  vtkPrefix_ = cfg.getString("vtk_prefix", "");
  vtkEvery_ = cfg.getInt("vtk_every", 0);
  profilesFile_ = cfg.getString("profiles_file", "");
  tEnd_ = real_t(cfg.getDouble("t_end"));
  maxSteps_ = cfg.getInt("max_steps", std::numeric_limits<int>::max());
  printEvery_ = cfg.getInt("print_every", 10);
  statsEvery_ = cfg.getInt("stats_every", 10);
  statsFile_ = cfg.getString("stats_file", "");
  summaryFile_ = cfg.getString("summary_file", "");
  const std::string restartFrom = cfg.getString("restart_from", "");
  restartFile_ = cfg.getString("restart_file", "");
  restartEvery_ = cfg.getInt("restart_every", 0);
  wallLimit_ = cfg.getDouble("wall_time_limit", 0.0);
  avgPrefix_ = cfg.getString("plane_avg_prefix", "");
  avgEvery_ = cfg.getInt("plane_avg_every", 0);
  avgStart_ = cfg.getDouble("plane_avg_start", 0.0);
  if (!(tEnd_ > 0)) throw std::invalid_argument("t_end must be > 0");
  if (dtFixed_ < 0) throw std::invalid_argument("dt must be >= 0");
  if (steadyTol_ < 0) throw std::invalid_argument("steady_tol must be >= 0");
  if (steadyTol_ > 0 && statsEvery_ <= 0)
    throw std::invalid_argument("steady_tol needs stats_every > 0");
  if (restartEvery_ < 0 || avgEvery_ < 0 || wallLimit_ < 0)
    throw std::invalid_argument("restart_every, plane_avg_every, wall_time_limit must be >= 0");
  if (restartEvery_ > 0 && restartFile_.empty())
    throw std::invalid_argument("restart_every needs restart_file");
  if (avgEvery_ > 0) avg_ = std::make_unique<PlaneAverages>(grid_);

  fields_.addVelocity();
  Field* vel[3] = {&fields_.get("u"), &fields_.get("v"), &fields_.get("w")};
  for (int d = 0; d < 3; ++d) {
    vel_[d] = vel[d];
    if (grid_.axis(d).periodic()) continue;
    for (Side s : {Side::Lo, Side::Hi}) {
      const std::array<double, 3> uw = case_->wallVelocity(d, s);
      setNoSlipWall(*vel[0], *vel[1], *vel[2], d, s, {real_t(uw[0]), real_t(uw[1]), real_t(uw[2])});
    }
  }
  flow_ = std::make_unique<FractionalStep>(fields_, flowOpt_);

  if (!restartFrom.empty()) {
    const RestartInfo info =
        readRestart(restartFrom, grid_, {vel[0], vel[1], vel[2], &flow_->p()}, avg_.get());
    t_ = real_t(info.t);
    steps_ = int(info.steps);
    restarted_ = true;
    flow_->fillGhosts();
    startNote_ = "restarted from " + restartFrom + " at step " + std::to_string(steps_) +
                 ", t = " + std::to_string(info.t);
    if (avg_ && avg_->samples() > 0) {
      if (avg_->tFirst() < avgStart_ * (1 - 1e-12)) {
        startNote_ += "; plane averages discarded (began before plane_avg_start)";
        avg_->reset();
      } else {
        startNote_ += "; plane averages continued (" + std::to_string(avg_->samples()) +
                      " samples)";
      }
    }
    return;
  }

  if (!case_->initialize(*vel[0], *vel[1], *vel[2])) {
    for (int d = 0; d < 3; ++d) {
      Field& f = *vel[d];
      const Range3 r = f.active();
      for (int k = r.k0; k < r.k1; ++k)
        for (int j = r.j0; j < r.j1; ++j)
          for (int i = r.i0; i < r.i1; ++i) {
            const double x[3] = {f.coord(0, i), f.coord(1, j), f.coord(2, k)};
            f(i, j, k) = real_t(case_->velocity(d, x, 0.0));
          }
    }
  }
  flow_->fillGhosts();
  flow_->project(1);
  flow_->p().fill(0);
}

bool Simulation::finished() const {
  return steady_ || stopped_ || steps_ >= maxSteps_ ||
         t_ >= tEnd_ * (1 - 64 * std::numeric_limits<real_t>::epsilon());
}

real_t Simulation::nextDt() const {
  real_t dt = dtFixed_ > 0 ? dtFixed_ : stableDt(*vel_[0], *vel_[1], *vel_[2], flowOpt_.nu, dtOpt_).dt;
  const real_t left = tEnd_ - t_;
  // Land on t_end; absorb round-off so fixed dt = t_end/m takes exactly m steps.
  if (dt >= left * (1 - real_t(1e-6))) dt = left;
  return dt;
}

void Simulation::step(real_t dt) {
  rk_.step(*flow_, t_, dt);
  t_ += dt;
  ++steps_;
}

real_t Simulation::checkSteady() {
  real_t rate = std::numeric_limits<real_t>::infinity();
  for (int d = 0; d < 3; ++d) {
    const Field& f = *vel_[d];
    if (!prev_[d]) {
      prev_[d] = std::make_unique<Field>(f);
      continue;
    }
    if (d == 0) rate = 0;
    if (t_ > tPrev_) {
      const ConstFieldView F = f.view(), P = static_cast<const Field&>(*prev_[d]).view();
      const real_t m = parallel_max(f.active(), DNS_LAMBDA(int i, int j, int k) {
        return absval(F(i, j, k) - P(i, j, k));
      });
      rate = std::max(rate, m / (t_ - tPrev_));
    }
    *prev_[d] = f;
  }
  tPrev_ = t_;
  rate_ = rate;
  if (steadyTol_ > 0 && rate < steadyTol_) steady_ = true;
  return rate;
}

void Simulation::writeVtk(const std::string& path) {
  VtrWriter w(grid_);
  w.addVector("velocity", *vel_[0], *vel_[1], *vel_[2]);
  for (int m = 0; m < fields_.size(); ++m)
    if (fields_[m].loc() == Loc::Cell) w.addScalar(fields_[m].name(), fields_[m]);
  w.write(path, double(t_));
}

void Simulation::writeVtkStep() {
  if (vtkPrefix_.empty()) return;
  char suffix[32];
  std::snprintf(suffix, sizeof suffix, "_%06d.vtr", steps_);
  const std::string path = vtkPrefix_ + suffix;
  writeVtk(path);
  if (!pvd_) {
    pvd_ = std::make_unique<PvdWriter>(vtkPrefix_ + ".pvd");
    if (restarted_) pvd_->resume(double(t_)); // keep the snapshots up to the restart
  }
  pvd_->add(double(t_), path);
}

void Simulation::writeProfiles(const std::string& path) {
  std::FILE* f = openOutput(path);
  FileCloser closer{f};
  Field& p = flow_->p();
  p.fillGhosts();
  const Field* fields[4] = {vel_[0], vel_[1], vel_[2], &p};
  double centre[3];
  for (int d = 0; d < 3; ++d) centre[d] = 0.5 * (grid_.axis(d).x0() + grid_.axis(d).x1());
  std::fprintf(f, "axis,field,coord,value\n");
  for (int a = 0; a < 3; ++a) {
    if (grid_.axis(a).n() < 2) continue;
    for (const Field* fld : fields) {
      const LineProfile lp = lineProfile(*fld, a, centre);
      for (std::size_t m = 0; m < lp.coord.size(); ++m)
        std::fprintf(f, "%c,%s,%.12e,%.12e\n", "xyz"[a], fld->name().c_str(), lp.coord[m],
                     lp.value[m]);
    }
  }
}

void Simulation::writeRestart(const std::string& path) {
  const GlobalStats s = statistics();
  if (!std::isfinite(double(s.kineticEnergy)))
    throw std::runtime_error("not writing restart '" + path + "': solution is not finite");
  ::dns::writeRestart(path, grid_, double(t_), steps_, {vel_[0], vel_[1], vel_[2], &flow_->p()},
                      avg_.get());
}

void Simulation::writeCheckpoint() {
  if (!restartFile_.empty()) writeRestart(restartFile_);
  if (avg_ && !avgPrefix_.empty() && avg_->samples() > 0) avg_->write(avgPrefix_, double(flowOpt_.nu));
}

ChannelMonitor Simulation::channelMonitor() const {
  return ::dns::channelMonitor(*vel_[0], flowOpt_.nu);
}

GlobalStats Simulation::statistics() {
  return stats_.compute(*vel_[0], *vel_[1], *vel_[2], flowOpt_.nu);
}

VelocityErrors Simulation::errors() const {
  if (!case_->hasExactSolution())
    throw std::logic_error(std::string(case_->name()) + " has no exact solution");
  const double t = t_;
  const FlowCase& c = *case_;
  return velocityErrors(vel_, [&](int d, const double x[3]) { return c.velocity(d, x, t); });
}

void Simulation::writeStatsRow(std::FILE* f, real_t dt) {
  const GlobalStats s = statistics();
  if (!std::isfinite(double(s.kineticEnergy)))
    throw std::runtime_error("solution blew up at step " + std::to_string(steps_) +
                             ", t = " + std::to_string(double(t_)));
  if (!f) return;
  std::fprintf(f, "%d,%.10e,%.6e,%.12e,%.12e,%.10e,%.8e,%.4e,%d", steps_, double(t_), double(dt),
               double(s.kineticEnergy), case_->kineticEnergy(t_), double(s.dissipation),
               double(s.maxVelocity), double(s.divergence), flow_->lastProjection().poisson.iterations);
  if (case_->hasExactSolution()) {
    const VelocityErrors e = errors();
    std::fprintf(f, ",%.8e,%.8e", e.l2, e.max);
  }
  if (steadyTol_ > 0) std::fprintf(f, ",%.6e", double(rate_));
  if (case_->isChannel()) {
    const ChannelMonitor c = channelMonitor();
    const double h = 0.5 * grid_.y().length();
    std::fprintf(f, ",%.10e,%.8e,%.8e,%.6e", c.bulk, c.tauLo, c.tauHi,
                 std::sqrt(std::abs(0.5 * (c.tauLo + c.tauHi))) * h / double(flowOpt_.nu));
  }
  std::fprintf(f, "\n");
  std::fflush(f); // follow long runs with tail -f
}

void Simulation::run(std::FILE* log) {
  // A restarted run appends to the stats file of the run it continues (rows
  // after the restart step that a killed job wrote may repeat: keep the last).
  const bool append = restarted_ && !statsFile_.empty() && std::filesystem::exists(statsFile_);
  std::FILE* stats = statsFile_.empty() ? nullptr : openOutput(statsFile_, append ? "a" : "w");
  FileCloser closeStats{stats};
  if (stats && !append) {
    std::fprintf(stats, "step,t,dt,ke,ke_exact,dissipation,max_u,div_rms,pcg_iters%s%s%s\n",
                 case_->hasExactSolution() ? ",err_l2,err_max" : "", steadyTol_ > 0 ? ",du_dt" : "",
                 case_->isChannel() ? ",ub,tau_lo,tau_hi,re_tau" : "");
  }
  const bool exact = case_->hasExactSolution();
  const bool channel = case_->isChannel();
  const double h = 0.5 * grid_.y().length();
  if (log && !startNote_.empty()) std::fprintf(log, "  %s\n", startNote_.c_str());

  const auto logLine = [&](real_t dt) {
    if (!log) return;
    const GlobalStats s = statistics();
    std::fprintf(log, "  %7d  t %10.5f  dt %.3e  KE %.8e", steps_, double(t_), double(dt),
                 double(s.kineticEnergy));
    if (exact) std::fprintf(log, " (exact %+.2e)", double(s.kineticEnergy) / case_->kineticEnergy(t_) - 1);
    std::fprintf(log, "  eps %.3e  |div| %.1e  pcg %d", double(s.dissipation),
                 double(s.divergence), flow_->lastProjection().poisson.iterations);
    if (steadyTol_ > 0 && steps_ > 0) std::fprintf(log, "  du/dt %.1e", double(rate_));
    if (channel) {
      const ChannelMonitor c = channelMonitor();
      std::fprintf(log, "  Ub %.5f  Re_tau %.2f", c.bulk,
                   std::sqrt(std::abs(0.5 * (c.tauLo + c.tauHi))) * h / double(flowOpt_.nu));
    }
    std::fprintf(log, "\n");
    std::fflush(log);
  };

  if (steadyTol_ > 0) checkSteady();
  if (!restarted_) writeStatsRow(stats, 0);
  logLine(0);
  if (!restarted_) writeVtkStep();
  const auto elapsed = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart_).count();
  };
  // Wall time of the step loop (in-loop output included). fence(): GPU kernels
  // are asynchronous, so wait for them before reading the clock. The first
  // step is reported separately: it pays one-time costs (lazy CUDA module
  // loading, cuFFT plans, a cold PCG start).
  using Clock = std::chrono::steady_clock;
  const auto seconds = [](Clock::duration d) { return std::chrono::duration<double>(d).count(); };
  fence();
  const Clock::time_point tStart = Clock::now();
  Clock::time_point tFirst = tStart;
  int firstSteps = -1;
  real_t dt = 0;
  while (!finished()) {
    dt = nextDt();
    step(dt);
    if (avg_ && double(t_) >= avgStart_ && steps_ % avgEvery_ == 0)
      avg_->sample(*vel_[0], *vel_[1], *vel_[2], flow_->p(), double(t_));
    if (stopRequested() || (wallLimit_ > 0 && elapsed() > wallLimit_)) {
      const bool done = finished();
      stopped_ = !done; // stopped before reaching the end
      if (log && stopped_)
        std::fprintf(log, "  stopping at step %d (%s)\n", steps_,
                     stopRequested() ? "stop requested" : "wall_time_limit");
    }
    if (statsEvery_ > 0 && (steps_ % statsEvery_ == 0 || finished())) {
      if (steadyTol_ > 0) checkSteady();
      writeStatsRow(stats, dt);
    }
    const bool last = finished();
    if (printEvery_ > 0 && (steps_ % printEvery_ == 0 || last)) logLine(dt);
    if (vtkEvery_ > 0 && steps_ % vtkEvery_ == 0 && !last) writeVtkStep();
    if (restartEvery_ > 0 && steps_ % restartEvery_ == 0 && !last) writeCheckpoint();
    if (!flow_->lastProjection().poisson.converged && log)
      std::fprintf(log, "  warning: Poisson solve not converged at step %d\n", steps_);
    if (firstSteps < 0) {
      fence();
      tFirst = Clock::now();
      firstSteps = steps_;
    }
  }
  fence();
  const Clock::time_point tEnd = Clock::now();
  const double wallSteps = seconds(tEnd - tStart);
  const double perStep = steps_ > firstSteps && firstSteps >= 0
                             ? seconds(tEnd - tFirst) / (steps_ - firstSteps)
                             : wallSteps / std::max(steps_, 1);
  writeVtkStep();
  if (!profilesFile_.empty()) writeProfiles(profilesFile_);
  writeCheckpoint();
  if (log && !restartFile_.empty())
    std::fprintf(log, "  restart written: %s (step %d, t = %.6f)\n", restartFile_.c_str(), steps_,
                 double(t_));

  const GlobalStats s = statistics();
  if (!std::isfinite(double(s.kineticEnergy)))
    throw std::runtime_error("solution blew up (non-finite kinetic energy)");
  VelocityErrors e;
  if (exact) e = errors();
  const double keExact = case_->kineticEnergy(t_);

  if (log) {
    std::fprintf(log, "done: %d steps, t = %.6f%s, wall %.3f s (%.3f ms/step after the first)\n",
                 steps_, double(t_),
                 steady_ ? " (steady state)" : stopped_ ? " (stopped early: continue from the restart)" : "",
                 wallSteps, 1e3 * perStep);
    std::fprintf(log, "  KE %.10e", double(s.kineticEnergy));
    if (exact)
      std::fprintf(log, "  exact %.10e  rel. error %.3e\n  velocity error: L2 %.4e  max %.4e\n",
                   keExact, double(s.kineticEnergy) / keExact - 1, e.l2, e.max);
    else std::fprintf(log, "\n");
  }

  if (!summaryFile_.empty()) {
    std::FILE* f = openOutput(summaryFile_);
    FileCloser closeSummary{f};
    std::fprintf(f, "case = %s\ntime_scheme = %s\nadvection = %s\n", case_->name(),
                 toString(rk_.scheme()), toString(flowOpt_.advection));
    std::fprintf(f, "wall_steps = %.6e\ntime_per_step = %.6e\n", wallSteps, perStep);
    std::fprintf(f, "nx = %d\nny = %d\nnz = %d\nsteps = %d\nt = %.12e\nke = %.14e\n", grid_.nx(),
                 grid_.ny(), grid_.nz(), steps_, double(t_), double(s.kineticEnergy));
    if (exact)
      std::fprintf(f, "ke_exact = %.14e\nerr_l2 = %.8e\nerr_max = %.8e\n", keExact, e.l2, e.max);
    if (steadyTol_ > 0)
      std::fprintf(f, "steady = %s\ndu_dt = %.6e\n", steady_ ? "true" : "false", double(rate_));
    std::fprintf(f, "completed = %s\n", stopped_ ? "false" : "true");
    if (channel) {
      const ChannelMonitor c = channelMonitor();
      std::fprintf(f, "ub = %.12e\nre_tau = %.8e\n", c.bulk,
                   std::sqrt(std::abs(0.5 * (c.tauLo + c.tauHi))) * h / double(flowOpt_.nu));
    }
  }
}

} // namespace dns
