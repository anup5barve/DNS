#pragma once
// Ghost-cell filling from a field's BCs (bc/BC.hpp).
//
// Directions are filled in order x, y, z, each pass over the full stored extent
// of the other two directions, so edges and corners get the tensor-product
// extension of the interior. Along direction d, with n cells:
//
//   cell-centred (c = 0..n-1 interior), ghost m = 0..ng-1:
//     Dirichlet : phi(-1-m) = 2g - phi(m)
//     Neumann   : phi(-1-m) = phi(m) - q (xc(m) - xc(-1-m))
//   staggered (faces 0 and n on the boundary), m = 1..ng:
//     Dirichlet : phi(0) = g,                     phi(-m) = 2g - phi(m)
//     Neumann   : phi(0) = phi(1) - q dx(0),      phi(-m) = phi(m) - q (xf(m) - xf(-m))
//   (high side mirrored), periodic: phi(c) = phi(c mod n) outside [0, n).
//
// Ghost geometry mirrors the interior about walls (mesh/Grid.hpp), so both
// rules are exact for fields linear in x_d on stretched grids: a Dirichlet
// value is matched by the mean of the two cells straddling the wall.
//
// Wall directions need n >= ng.

#include "bc/BC.hpp"
#include "fields/Field.hpp"

#include <array>

namespace dns {

// Throws std::invalid_argument if the field's BCs are unset or inconsistent
// with the grid (periodic BC on a wall axis or vice versa, NoSlip on a
// non-velocity field, too few cells for the ghost layers).
void validateBCs(const Field& f);

void fillGhosts(Field& f);

// Only the first `layers` (0..ng) ghost layers, over the transverse range
// extended by `layers`: enough for stencils of that half-width (1 for the
// Laplacian and gradient) at a fraction of the cost on small or 2-D grids.
// Boundary faces of staggered wall directions are always set.
void fillGhosts(Field& f, int layers);

// No-slip wall on side (d, s) for the velocity components u, v, w (FaceX,
// FaceY, FaceZ). Tangential components take wallVelocity; the normal component
// is always 0.
void setNoSlipWall(Field& u, Field& v, Field& w, int d, Side s,
                   std::array<real_t, 3> wallVelocity = {0, 0, 0});

} // namespace dns
