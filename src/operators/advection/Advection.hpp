#pragma once
// Conservative advection term  out = scale * div(u phi)  (or += with Assign::Add)
// for phi at any location, transported by the staggered velocity (u, v, w).
//
// Finite volume over phi's control volume. Along direction d the flux u_d phi
// is taken at the control-volume faces:
//   phi cell-centred along d : flux at faces xf(f), u_d read there; if phi is
//     staggered along another direction e (momentum, cross terms), u_d is
//     interpolated linearly along e to phi's face.
//   phi staggered along d    : flux at centres xc(c), u_d = average of the two
//     neighbouring faces (xc is their midpoint).
// phi at the flux point comes from the scheme (operators/advection/Schemes.hpp).
// The flux difference is divided by the control-volume width (dx or dxf).
//
// Overall order: Central2 2, Upwind1 1, QUICK 2 (its 3rd-order interpolation
// is limited by the 2nd-order flux difference). Sum of control volume * out
// telescopes to the boundary fluxes, so it is zero on periodic domains.
//
// Ghosts of phi and of u, v, w must be filled (ghostsNeeded(scheme) layers).

#include "operators/Operators.hpp"
#include "operators/advection/Schemes.hpp"

namespace dns {

void advection(AdvectionScheme scheme, const Field& u, const Field& v, const Field& w,
               const Field& phi, Field& out, real_t scale = 1, Assign mode = Assign::Set);

} // namespace dns
