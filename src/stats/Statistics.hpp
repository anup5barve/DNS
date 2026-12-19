#pragma once
// Domain statistics of the staggered velocity field. Volume averages use each
// point's own control volume (dxf along its staggered direction, dx across) over
// field.active(), divided by the domain volume V:
//
//   kineticEnergy  (1/V) sum_d sum dV u_d^2 / 2
//   dissipation    -(nu/V) sum_d sum dV u_d lap(u_d)
//                  = nu <|grad u|^2> exactly on periodic grids (summation by
//                  parts with the discrete operators), so with an
//                  energy-conserving advection scheme dKE/dt = -dissipation
//                  holds for the semi-discrete equations. With walls it also
//                  contains the boundary flux of u lap u.
//   maxVelocity    max_d max |u_d|
//   divergence     volume-weighted RMS of div(u) over the cells
//
// Velocity ghosts must be filled. Scratch fields (Laplacian, divergence) are
// allocated per call, one at a time, so they cost no memory between calls.

#include "fields/Field.hpp"

#include <functional>
#include <vector>

namespace dns {

struct GlobalStats {
  real_t kineticEnergy = 0;
  real_t dissipation = 0;
  real_t maxVelocity = 0;
  real_t divergence = 0;
};

class Statistics {
public:
  explicit Statistics(const Grid& grid);

  GlobalStats compute(const Field& u, const Field& v, const Field& w, real_t nu);
};

// (1/V) sum over f.active() of dV f^2 / 2.
real_t meanSquareHalf(const Field& f);

// Volume-weighted RMS over the cells, sqrt(sum V f^2 / sum V), f on Loc::Cell.
real_t rmsCells(const Field& f);

// Error of the velocity against an analytic field exact(d, x) at the active
// points: volume-weighted RMS over all components, sqrt(sum_d sum dV e^2 / V),
// and the max over all components. Host loop (diagnostics only).
struct VelocityErrors {
  double l2 = 0, max = 0;
};
using VelocityFn = std::function<double(int d, const double x[3])>;
VelocityErrors velocityErrors(const Field* const vel[3], const VelocityFn& exact);

// Same norms of a - b, both velocity sets on one grid.
VelocityErrors velocityDifference(const Field* const a[3], const Field* const b[3]);

// Values of f along the grid line in direction `axis` through `point` (its
// coordinates across the line are used; along it, ignored). Along the axis f
// is taken at its own points (faces or centres) of the non-ghost range; when f
// is cell-centred along a wall axis the two wall values (mean of the first
// interior and ghost point: exact for Dirichlet data) are added at the ends.
// Across the line f is linearly interpolated between its points, which is exact
// when `point` coincides with them (e.g. the domain centre of an even, symmetric
// grid). Ghosts must be filled. Host loop.
struct LineProfile {
  std::vector<double> coord, value;
};
LineProfile lineProfile(const Field& f, int axis, const double point[3]);

} // namespace dns
