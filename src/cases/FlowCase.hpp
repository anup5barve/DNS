#pragma once
// Flow cases: initial conditions, wall velocities, body forces and, where
// known, exact solutions of the incompressible Navier-Stokes equations.
// Coordinates are measured from each axis' origin x0, U = u0.
//
// Periodic boxes (wavenumbers k_d = 2 pi / L_d):
//   taylor_green_2d  in the plane (a, b) = xy | yz | zx, translated by a uniform
//                    velocity c (translate_x/y/z, any direction; Galilean):
//                      xi = x - c t,   F = exp(-nu (ka^2 + kb^2) t)
//                      u_a = c_a + U sin(ka xi_a) cos(kb xi_b) F
//                      u_b = c_b - U (ka/kb) cos(ka xi_a) sin(kb xi_b) F
//                    Exact: vorticity is a linear function of the stream
//                    function, so the nonlinear term is a pure gradient.
//   taylor_green_3d  u =  U sin(kx x) cos(ky y) cos(kz z)
//                    v = -U (kx/ky) cos(kx x) sin(ky y) cos(kz z),   w = 0
//                    Initial condition only (no exact solution; the standard
//                    transition benchmark at Re = U/(k nu) = 1600).
//   abc              Arnold-Beltrami-Childress, cubic box (one k):
//                      u = (A sin kz + C cos ky) F,  v = (B sin kx + A cos kz) F,
//                      w = (C sin ky + B cos kx) F,  F = exp(-nu k^2 t)
//                    Exact 3-D solution: curl u = k u, so u.grad u = grad |u|^2/2
//                    is balanced by the pressure.
// All three are exactly divergence-free in the continuum. Sampled on the
// staggered grid, abc is discretely divergence-free on any grid, Taylor-Green
// on uniform grids with equal cell counts in its plane; otherwise the initial
// projection removes an O(h^2) divergence.
//
// Wall-bounded (non-periodic sides are no-slip walls, see app/Simulation.hpp):
//   poiseuille       Plane channel: x periodic (streamwise), y walls, z periodic.
//                    Driven by the body force f_x = 2 nu U / h^2 (h = ly/2), whose
//                    steady state is u = U (1 - eta^2), eta = (y - y_mid)/h.
//                    Starts from rest (from_rest [true]) with the exact start-up
//                    solution (k_n = (2n+1) pi/2):
//                      u = U sum_n a_n (1 - exp(-k_n^2 nu t / h^2)) cos(k_n eta),
//                      a_n = 4 (-1)^n / k_n^3   (cosine series of 1 - eta^2)
//                    or, from_rest = false, from the steady parabola (exact for
//                    all t). Needs nu > 0.
//   turbulent_channel
//                    Turbulent plane channel at fixed Re_tau = u_tau h / nu
//                    (constant pressure gradient): x periodic, y walls (h = ly/2),
//                    z periodic, driven by f_x = u_tau^2 / h (u_tau [1]). Initial
//                    field = Reichardt's law of the wall,
//                      U+ = ln(1 + 0.41 y+)/0.41 + 7.8 (1 - e^{-y+/11} - (y+/11) e^{-y+/3}),
//                    y+ = wall distance * u_tau / nu, plus divergence-free random
//                    fluctuations u' = curl(psi), psi = sum over `perturbation_modes`
//                    [24] oblique waves (x and z wavenumbers 1..4 and -8..8
//                    fundamentals, random phases/directions from `seed` [1])
//                    times (1 - eta^2)^2, so u' = 0 at the walls. They are
//                    scaled to an RMS (over components and volume) of
//                    `perturbation` [1] * u_tau. The fields are set by a kernel
//                    (initialize()), so large GPU grids start in milliseconds.
//                    No exact solution; Simulation adds bulk velocity and wall
//                    shear (Re_tau) columns to the stats file.
//   cavity           Lid-driven cavity: x, y walls (z periodic for 2-D, or walls),
//                    lid y = y1 moving with u = U; starts from rest. Re = U lx / nu.
//                    No exact solution: compare with Ghia et al. 1982
//                    (data/ghia1982_*.csv, scripts/wall_flows.py).

#include "bc/BC.hpp"
#include "fields/Field.hpp"
#include "io/Config.hpp"
#include "mesh/Grid.hpp"

#include <array>
#include <memory>
#include <string>

namespace dns {

class FlowCase {
public:
  virtual ~FlowCase() = default;
  virtual const char* name() const = 0;
  virtual bool hasExactSolution() const = 0;

  // Velocity component d at x and time t; at t = 0 this is the initial condition.
  virtual double velocity(int d, const double x[3], double t) const = 0;

  // Exact domain mean of |u|^2 / 2; NaN without an exact solution.
  virtual double kineticEnergy(double t) const = 0;

  // Constant body force (acceleration) f in du/dt = ... + f.
  virtual std::array<double, 3> bodyForce() const { return {0, 0, 0}; }

  // Velocity of the no-slip wall on side (d, s) of a non-periodic axis; its
  // normal component is ignored (walls are impermeable).
  virtual std::array<double, 3> wallVelocity(int /*d*/, Side /*s*/) const { return {0, 0, 0}; }

  // Sets the initial velocity at the active points itself (e.g. with a kernel)
  // and returns true; false (default): the caller samples velocity(d, x, 0) on
  // the host.
  virtual bool initialize(Field& /*u*/, Field& /*v*/, Field& /*w*/) const { return false; }

  // Plane channel (x periodic, y walls): monitor bulk velocity and wall shear.
  virtual bool isChannel() const { return false; }

  // Extra lines for the run log (e.g. resolution in wall units); may be empty.
  virtual std::string describe(const Grid& /*grid*/) const { return {}; }
};

// Reads `case` and its parameters (u0, plane, translate_x/y/z, abc_a/b/c,
// from_rest, u_tau, perturbation, perturbation_modes, seed). Throws std::invalid_argument if the grid does not suit the case
// (e.g. a non-periodic axis in the flow plane).
std::unique_ptr<FlowCase> makeFlowCase(const Config& cfg, const Grid& grid, double nu);

} // namespace dns
