#pragma once
// Jacobi-preconditioned conjugate gradients, matrix-free.
//
// The cell Laplacian L is not symmetric on stretched grids, but A = -V L is
// (V = cell volume): its x-coupling between neighbours is dy dz / dxf, the same
// from both sides, and likewise across periodic seams and mirrored walls. A is
// positive definite, or semi-definite with the constant nullspace when the
// problem is singular. So CG runs on A e = -V r, where r = rhs - L(p) is the
// residual of the initial guess with p's real BCs and e is the correction,
// whose ghosts use the homogeneous version of those BCs. Non-zero Neumann or
// Dirichlet values thus only enter through the initial residual.
//
// Singular problems: A's range is orthogonal to the constant vector, so the
// initial residual is made to sum to zero by removing a constant from rhs.
//
// Per iteration: one ghost fill and three fused kernels (A d with d.Ad, the
// x/r/z update with r.z and |r|, the direction update).

#include "poisson/PoissonSolver.hpp"

namespace dns {

class PcgSolver final : public PoissonSolver {
public:
  explicit PcgSolver(const Grid& grid, const PoissonOptions& opt = {});

  const char* name() const override { return "pcg"; }
  const PoissonOptions& options() const { return opt_; }

  PoissonStats solve(Field& p, const Field& rhs) override;

private:
  const Grid* grid_;
  PoissonOptions opt_;
  Field r_, z_, d_, Ad_, invDiag_;
};

} // namespace dns
