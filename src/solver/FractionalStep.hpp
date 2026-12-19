#pragma once
// Incompressible Navier-Stokes by the fractional-step (projection) method,
// projecting at every Runge-Kutta stage.
//
//   du/dt = F(u) - grad p,   div u = 0,   F(u) = -div(u u) + nu lap(u) + f
//
// With the 2N registers of time/TimeIntegrator.hpp, stage k is
//   q  = A_k q + dt F(u)                      (addRhs)
//   u* = u + B_k q
//   lap(p) = div(u*) / (B_k dt)                (Poisson, p warm-started)
//   u  = u* - B_k dt grad p,   q -= dt grad p  (endStage)
// i.e. q_k = A_k q_{k-1} + dt (F_k - grad p_k): the RK scheme applied to the
// projected equations, with p the pressure at stage time t + C_k dt. Keeping
// q solenoidal makes p the pure stage pressure, so it is a good warm start.
// div(u) after each stage is the Poisson residual times B_k dt, i.e. about
// rtol * |div(u*)|, and does not accumulate: each projection uses div(u*).
//
// Fields come from a FieldRegistry: "u", "v", "w" must exist with their BCs
// set (walls: NoSlip/Dirichlet normal component), "p" is added if absent.
// Unset p BCs on wall sides become homogeneous Neumann, consistent with an
// impermeable wall. BCs must not change in time (the pressure correction
// assumes homogeneous normal-velocity data).

#include "fields/FieldRegistry.hpp"
#include "operators/advection/Schemes.hpp"
#include "poisson/PoissonSolver.hpp"
#include "time/TimeIntegrator.hpp"

#include <array>
#include <memory>

namespace dns {

struct FlowOptions {
  real_t nu = 0;
  AdvectionScheme advection = AdvectionScheme::Central2;
  std::array<real_t, 3> bodyForce = {0, 0, 0}; // constant f, e.g. a mean pressure gradient
  PoissonType poisson = PoissonType::Auto;
  PoissonOptions poissonOptions{};
};

struct ProjectionStats {
  PoissonStats poisson;
  real_t divBefore = 0; // volume-weighted RMS of div(u*)
};

class FractionalStep final : public RkSystem {
public:
  FractionalStep(FieldRegistry& fields, const FlowOptions& opt);

  const FlowOptions& options() const { return opt_; }
  Field& u(int d) { return *vel_[d]; }
  Field& p() { return *p_; }

  // RkSystem.
  std::vector<Field*> state() override { return {vel_[0], vel_[1], vel_[2]}; }
  void addRhs(real_t t, const std::vector<Field*>& out, real_t scale) override;
  void endStage(const RkStage& stage, const std::vector<Field*>& q) override;

  // Makes u divergence-free: lap(p) = div(u) / dtEff, u -= dtEff grad p. u's
  // ghosts must be filled; they are on exit. dtEff = 1 to project an initial
  // condition (p is then not a pressure).
  ProjectionStats project(real_t dtEff);

  const ProjectionStats& lastProjection() const { return last_; }

  // Volume-weighted RMS of div(u); u's ghosts must be filled.
  real_t divergenceNorm();

  void fillGhosts();

private:

  FlowOptions opt_;
  Field* vel_[3];
  Field* p_;
  Field div_;
  std::unique_ptr<PoissonSolver> poisson_;
  ProjectionStats last_;
};

} // namespace dns
