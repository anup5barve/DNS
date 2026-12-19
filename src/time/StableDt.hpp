#pragma once
// Stable time step from the convective (CFL) and viscous limits.
//
//   convective number  dt * max_cells sum_d |u_d| / dx_d
//                      |u_d| = max of the two faces of the cell
//   viscous number     dt * nu * sum_d lambda_d
//                      lambda_d = max over cells and faces along d of the
//                      Gershgorin bound on the spectral radius of the 1-D
//                      Laplacian rows, 2 (1/h_lo + 1/h_hi) / h (4/dx^2 uniform)
//
// Both numbers are |dt * eigenvalue| bounds, so the schemes' stability
// boundaries apply directly (time/TimeScheme.hpp): viscous <= realStability
// (RK2 2, RK3 2.51), convective <= imagStability for central advection (RK3
// sqrt(3); RK2 needs margin and some dissipation). Advection and diffusion
// limits are applied separately: dt = min(dtConvective, dtViscous, dtMax).

#include "fields/Field.hpp"

#include <limits>

namespace dns {

struct DtOptions {
  real_t cfl = real_t(0.5);
  real_t viscous = real_t(1.0);
  real_t dtMax = std::numeric_limits<real_t>::max();
};

struct DtLimits {
  real_t dt, convective, viscous; // limits are max() when the term is absent
};

// u, v, w on FaceX, FaceY, FaceZ; reads only non-ghost points.
DtLimits stableDt(const Field& u, const Field& v, const Field& w, real_t nu,
                  const DtOptions& opt = {});

// sum_d lambda_d of the grid (see above); viscous limit = viscous / (nu * this).
real_t laplacianSpectralBound(const Grid& grid);

} // namespace dns
