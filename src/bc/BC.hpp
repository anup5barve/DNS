#pragma once
// Boundary-condition descriptors: one BC per domain side and field, applied by
// fillGhosts() (bc/BoundaryConditions.hpp).
//
//   Periodic  : set automatically on periodic grid axes, invalid elsewhere.
//   Dirichlet : phi = value on the boundary.
//   Neumann   : d(phi)/dx_d = value on the boundary. The derivative is along
//               +x_d on both sides (not the outward normal).
//   NoSlip    : velocity components only. Dirichlet with the wall velocity:
//               the normal component is 0 (impermeable wall), a tangential
//               component takes `value` (moving wall, e.g. a lid).

#include "core/Types.hpp"

#include <string>

namespace dns {

enum class BCType { Unset, Periodic, Dirichlet, Neumann, NoSlip };
enum class Side { Lo = 0, Hi = 1 };

struct BC {
  BCType type = BCType::Unset;
  real_t value = 0;

  static BC periodic() { return {BCType::Periodic, 0}; }
  static BC dirichlet(real_t v) { return {BCType::Dirichlet, v}; }
  static BC neumann(real_t dphidx) { return {BCType::Neumann, dphidx}; }
  static BC noSlip(real_t wallVelocity = 0) { return {BCType::NoSlip, wallVelocity}; }
};

// BCs of one field on the six sides, indexed by (direction, side).
struct FieldBC {
  BC side[3][2];

  BC& operator()(int d, Side s) { return side[d][int(s)]; }
  const BC& operator()(int d, Side s) const { return side[d][int(s)]; }
};

BCType bcTypeFromString(const std::string& name); // periodic | dirichlet | neumann | noslip
const char* toString(BCType t);

} // namespace dns
