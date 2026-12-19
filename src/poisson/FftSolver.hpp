#pragma once
// Direct Poisson solver: FFT in two periodic, uniform directions, tridiagonal
// solves in the third (any spacing, any BC: Dirichlet, Neumann or periodic).
//
// In a periodic direction with uniform width h the cell Laplacian is
// (p_{i+1} - 2 p_i + p_{i-1}) / h^2, diagonalised by the DFT with eigenvalues
// -4/h^2 sin^2(pi k / n). So for every wavenumber pair (ka, kb) the problem is
// one tridiagonal system along the third direction t, the same stencil as
// operators/Operators.hpp:
//   lo_c (q_{c-1} - q_c) + hi_c (q_{c+1} - q_c) + lambda q_c = rhs_c,
//   lo_c = 1/(dx(c) dxf(c)), hi_c = 1/(dx(c) dxf(c+1)), lambda = lambda_a + lambda_b,
// with BCs folded into the first and last rows (homogeneous part) and the
// right-hand side (BC values), exactly as fillGhosts() would set the ghosts.
// Periodic t: cyclic system (Sherman-Morrison). Thomas without pivoting is
// stable: rows are diagonally dominant, strictly for lambda < 0.
//
// Singular problems (no Dirichlet side): the constant removed from rhs and the
// zero-mean p follow the PoissonSolver contract (same as PcgSolver); the
// (0, 0) mode fixes its last unknown to 0 and drops its last equation, which
// holds by compatibility.
//
// Requirements (throws std::invalid_argument otherwise): at least two
// directions periodic with uniform widths. t is the remaining direction; if all
// three qualify, a direction with one cell, else y. A direction of one cell is
// allowed anywhere (2-D runs). Cost: two real 2-D FFTs of the field and one
// line sweep; no iterations, no warm start. Work memory ~3 cell fields.
//
// Stats: iterations = 0; residual = volume-weighted RMS of lap(p) - (rhs - c)
// (round-off, computed after the solve), residual0 = the norm of rhs - c;
// converged = residual is finite (the solve is exact up to round-off).

#include "fft/Fft.hpp"
#include "poisson/PoissonSolver.hpp"

#include <memory>

namespace dns {

class FftSolver final : public PoissonSolver {
public:
  // Options are unused: the solve is direct.
  explicit FftSolver(const Grid& grid, const PoissonOptions& opt = {});

  const char* name() const override { return "fft"; }
  int lineDirection() const { return t_; } // the tridiagonal direction

  PoissonStats solve(Field& p, const Field& rhs) override;

  // True if the grid has two periodic directions with uniform widths.
  static bool supports(const Grid& grid);

private:
  void prepareLines(const FieldBC& bc);

  const Grid* grid_;
  int a_, b_, t_; // FFT directions (a fastest in the packed arrays) and line direction
  int nA_, nB_, nT_;
  std::unique_ptr<RealFft2D> fft_;
  Array<real_t> work_;   // packed [t][b][a]
  Array<Cplx> spec_;     // [t][kb][ka], ka <= nA/2
  Array<real_t> cp_, z_; // Thomas sweep coefficients; Sherman-Morrison vector
  Array<real_t> lamA_, lamB_, lo_, hi_, diag_; // eigenvalues; t-direction rows
  // Line coefficients are rebuilt when p's BC types along t change.
  int bcKey_ = -1;
  bool cyclic_ = false, singular_ = false;
};

} // namespace dns
