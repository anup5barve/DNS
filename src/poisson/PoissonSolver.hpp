#pragma once
// Pressure Poisson solvers: laplacian(p) = rhs on the cells, where laplacian is
// the cell-centred operator of operators/Operators.hpp (== D(G p)), with p's
// BCs: Periodic, Neumann or Dirichlet per side (NoSlip is velocity-only).
//
// Singular problems (every side Periodic or Neumann) are solvable only if the
// volume integral of rhs matches the boundary fluxes. The solver removes the
// mismatch as a constant, i.e. solves laplacian(p) = rhs - compatibility, and
// returns p with zero volume-weighted mean.
//
// p's contents on entry are the initial guess (warm start). On exit its ghosts
// are filled. Solvers own their work fields, so one instance serves one grid.

#include "fields/Field.hpp"

#include <memory>
#include <string>

namespace dns {

struct PoissonOptions {
  // Converged when the residual norm <= max(rtol * ref, atol), with ref the
  // norm of rhs, or of the initial residual if rhs is zero (boundary data
  // only). Norm: volume-weighted RMS over the cells, sqrt(sum V e^2 / sum V).
  real_t rtol = sizeof(real_t) == 8 ? real_t(1e-10) : real_t(1e-5);
  real_t atol = 0;
  int maxIter = 10000;
};

struct PoissonStats {
  int iterations = 0;
  real_t residual0 = 0; // initial residual norm (after the compatibility fix)
  real_t residual = 0;  // final residual norm (recurrence estimate)
  real_t compatibility = 0; // constant removed from rhs (singular problems only)
  bool singular = false;
  bool converged = false;
};

class PoissonSolver {
public:
  virtual ~PoissonSolver() = default;
  virtual const char* name() const = 0;

  // p and rhs on Loc::Cell of the solver's grid. Throws std::invalid_argument
  // on wrong locations/grids or invalid BCs. Non-convergence is reported in the
  // stats, not thrown.
  virtual PoissonStats solve(Field& p, const Field& rhs) = 0;
};

// PCG: any grid and BCs (poisson/PcgSolver.hpp). FFT: direct, needs two
// periodic uniform directions (poisson/FftSolver.hpp). Auto: FFT when the grid
// allows it, else PCG. TODO(Step 10): multigrid.
enum class PoissonType { PCG, FFT, Auto };

std::unique_ptr<PoissonSolver> makePoissonSolver(PoissonType type, const Grid& grid,
                                                 const PoissonOptions& opt = {});

PoissonType poissonTypeFromString(const std::string& name); // pcg | fft | auto
const char* toString(PoissonType t);

// True if no side of f's BCs is Dirichlet (Laplacian has the constant nullspace).
bool isSingular(const FieldBC& bc);

} // namespace dns
