#include "poisson/FftSolver.hpp"

#include "bc/BoundaryConditions.hpp"
#include "operators/Operators.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace dns {

namespace fftimpl {
// Named (not anonymous): encloses CUDA extended lambdas (core/Backend.hpp).

DNS_INLINE Cplx operator-(Cplx a, Cplx b) { return {a.re - b.re, a.im - b.im}; }
DNS_INLINE Cplx operator*(real_t s, Cplx a) { return {s * a.re, s * a.im}; }

// Thomas sweep over rows 0..m-1 of a line with stride S:
//   sub[c] x_{c-1} + (diag[c] + lam [+ adj0 if c == 0] [+ adjL if c == m-1]) x_c + sup[c] x_{c+1} = d_c
// (sub[0] and sup[m-1] ignored). d is overwritten with x. The first solve of a
// matrix stores the elimination coefficients in cp; later solves with the same
// matrix (computeCp = false) reuse them.
template <class T>
DNS_INLINE void triSolve(T* d, idx_t S, real_t* cp, int m, const real_t* sub, const real_t* sup,
                         const real_t* diag, real_t lam, real_t adj0, real_t adjL, bool computeCp) {
  real_t b = diag[0] + lam + adj0 + (m == 1 ? adjL : real_t(0));
  if (computeCp) cp[0] = sup[0] / b;
  d[0] = (1 / b) * d[0];
  for (int c = 1; c < m; ++c) {
    b = diag[c] + lam + (c == m - 1 ? adjL : real_t(0));
    const real_t den = b - sub[c] * cp[(c - 1) * S];
    if (computeCp) cp[c * S] = sup[c] / den;
    d[c * S] = (1 / den) * (d[c * S] - sub[c] * d[(c - 1) * S]);
  }
  for (int c = m - 2; c >= 0; --c) d[c * S] = d[c * S] - cp[c * S] * d[(c + 1) * S];
}

// Cell Laplacian (operators/Operators.hpp), cell-centred in every direction.
DNS_INLINE real_t cellLaplacian(const GridView& g, const ConstFieldView& P, int i, int j, int k) {
  const int p[3] = {i, j, k};
  const real_t* q = &P(i, j, k);
  real_t sum = 0;
  for (int d = 0; d < 3; ++d) {
    const AxisView a = g.axis(d);
    const idx_t s = P.stride(d);
    const int c = p[d];
    sum += ((q[s] - q[0]) / a.dxf(c + 1) - (q[0] - q[-s]) / a.dxf(c)) / a.dx(c);
  }
  return sum;
}

struct SumPair {
  struct T {
    real_t a, b;
  };
  static constexpr T identity() { return {0, 0}; }
  DNS_INLINE T operator()(T x, T y) const { return {x.a + y.a, x.b + y.b}; }
};

bool uniformPeriodic(const Axis& ax) {
  if (!ax.periodic()) return false;
  // Widths are differences of face coordinates: round-off ~ eps * n relative,
  // plus one rounding to real_t.
  const real_t h = ax.dx(0);
  const real_t tol = std::max(real_t(1e-9), 8 * std::numeric_limits<real_t>::epsilon()) * h;
  for (int c = 1; c < ax.n(); ++c)
    if (std::abs(ax.dx(c) - h) > tol) return false;
  return true;
}

} // namespace fftimpl

using namespace fftimpl;

bool FftSolver::supports(const Grid& grid) {
  int n = 0;
  for (int d = 0; d < 3; ++d) n += uniformPeriodic(grid.axis(d));
  return n >= 2;
}

FftSolver::FftSolver(const Grid& grid, const PoissonOptions& /*opt*/) : grid_(&grid) {
  bool ok[3];
  int bad = 0;
  for (int d = 0; d < 3; ++d) bad += !(ok[d] = uniformPeriodic(grid.axis(d)));
  if (bad > 1)
    throw std::invalid_argument(
        "FftSolver: needs two periodic directions with uniform cells (use poisson = pcg)");
  t_ = 1;
  if (bad == 1) {
    for (int d = 0; d < 3; ++d)
      if (!ok[d]) t_ = d;
  } else {
    for (int d = 2; d >= 0; --d)
      if (grid.axis(d).n() == 1) t_ = d;
  }
  a_ = t_ == 0 ? 1 : 0;
  b_ = t_ == 2 ? 1 : 2;
  if (grid.axis(a_).n() == 1) std::swap(a_, b_); // a size-1 FFT direction goes last
  nA_ = grid.axis(a_).n();
  nB_ = grid.axis(b_).n();
  nT_ = grid.axis(t_).n();

  fft_ = std::make_unique<RealFft2D>(nA_, nB_, nT_);
  work_ = Array<real_t>(fft_->realSize());
  spec_ = Array<Cplx>(fft_->complexSize());
  cp_ = Array<real_t>(fft_->complexSize());

  // Eigenvalues of the periodic second differences, -4/h^2 sin^2(pi k / n).
  const double pi = 3.14159265358979323846;
  const int nAh = nA_ / 2 + 1;
  lamA_ = Array<real_t>(nAh);
  lamB_ = Array<real_t>(nB_);
  const double hA = grid.axis(a_).dx(0), hB = grid.axis(b_).dx(0);
  for (int k = 0; k < nAh; ++k) {
    const double s = std::sin(pi * k / nA_);
    lamA_[k] = real_t(-4 * s * s / (hA * hA));
  }
  for (int k = 0; k < nB_; ++k) {
    const double s = std::sin(pi * k / nB_);
    lamB_[k] = real_t(-4 * s * s / (hB * hB));
  }
  lo_ = Array<real_t>(nT_);
  hi_ = Array<real_t>(nT_);
  diag_ = Array<real_t>(nT_);
}

void FftSolver::prepareLines(const FieldBC& bc) {
  const Axis& ax = grid_->axis(t_);
  const BCType tl = bc(t_, Side::Lo).type, th = bc(t_, Side::Hi).type;
  const int key = int(tl) * 8 + int(th);
  if (key == bcKey_) return;
  bcKey_ = key;
  fence(); // the arrays may still be read by an earlier solve

  const int n = nT_;
  const bool periodic = tl == BCType::Periodic;
  singular_ = tl != BCType::Dirichlet && th != BCType::Dirichlet;
  cyclic_ = periodic && n >= 3;
  for (int c = 0; c < n; ++c) {
    const real_t lo = 1 / (ax.dx(c) * ax.dxf(c)), hi = 1 / (ax.dx(c) * ax.dxf(c + 1));
    lo_[c] = lo; // sub-diagonal: coupling to c-1
    hi_[c] = hi; // super-diagonal: coupling to c+1
    diag_[c] = -(lo + hi);
  }
  if (periodic) {
    if (n == 1) { // a cell coupled to itself: no t contribution
      lo_[0] = hi_[0] = diag_[0] = 0;
    } else if (n == 2) { // both neighbours are the other cell
      const real_t s0 = lo_[0] + hi_[0], s1 = lo_[1] + hi_[1];
      hi_[0] = s0;
      lo_[1] = s1;
      lo_[0] = hi_[1] = 0;
    }
  } else {
    // Homogeneous ghosts: Neumann q(-1) = q(0), Dirichlet q(-1) = -q(0).
    diag_[0] += tl == BCType::Neumann ? lo_[0] : -lo_[0];
    diag_[n - 1] += th == BCType::Neumann ? hi_[n - 1] : -hi_[n - 1];
    lo_[0] = hi_[n - 1] = 0;
  }
  if (cyclic_ && z_.size() != cp_.size()) z_ = Array<real_t>(cp_.size());
}

PoissonStats FftSolver::solve(Field& p, const Field& rhs) {
  detail::requireLoc(p, Loc::Cell, *grid_, "FftSolver::solve");
  detail::requireLoc(rhs, Loc::Cell, *grid_, "FftSolver::solve");
  detail::requireDistinct(rhs, p, "FftSolver::solve");
  validateBCs(p);
  prepareLines(p.bc());

  PoissonStats st;
  st.singular = singular_;

  // Inhomogeneous BC values along t move to the first/last row's rhs:
  // lap(p) = L0 p + bcTerm, so L0 p = rhs - bcTerm.
  const Axis& ax = grid_->axis(t_);
  const int n = nT_;
  real_t gLo = 0, gHi = 0;
  if (!ax.periodic()) {
    const BC lo = p.bc()(t_, Side::Lo), hi = p.bc()(t_, Side::Hi);
    const real_t c0 = 1 / (ax.dx(0) * ax.dxf(0)), c1 = 1 / (ax.dx(n - 1) * ax.dxf(n));
    gLo = lo.type == BCType::Neumann ? lo.value / ax.dx(0) : -2 * c0 * lo.value;
    gHi = hi.type == BCType::Neumann ? -hi.value / ax.dx(n - 1) : -2 * c1 * hi.value;
  }

  const GridView g = grid_->view();
  const Range3 cells = grid_->cells();
  const real_t vtot = real_t(grid_->volume());
  const int A = a_, B = b_, T = t_, nA = nA_, nB = nB_, nT = nT_, nAh = nA_ / 2 + 1;
  const ConstFieldView R = rhs.view();
  real_t* W = work_.data();

  // Pack rhs (+ BC terms) as [t][b][a]; sums for compatibility and the norm.
  const SumPair::T s = parallel_reduce(cells, SumPair{}, DNS_LAMBDA(int i, int j, int k) {
    const int c3[3] = {i, j, k};
    const int t = c3[T];
    const real_t r = R(i, j, k) + (t == 0 ? gLo : real_t(0)) + (t == nT - 1 ? gHi : real_t(0));
    W[(idx_t(t) * nB + c3[B]) * nA + c3[A]] = r;
    const real_t vol = g.vol(i, j, k);
    return SumPair::T{vol * r, vol * r * r};
  });
  const real_t compat = singular_ ? s.a / vtot : real_t(0);
  st.compatibility = compat;
  st.residual0 = std::sqrt(std::max(s.b / vtot - compat * compat, real_t(0)));

  fft_->forward(work_, spec_);

  // One tridiagonal system per (ka, kb); rows t are S apart.
  {
    Cplx* X = spec_.data();
    real_t* CP = cp_.data();
    real_t* Z = z_.data();
    const real_t *LA = lamA_.data(), *LB = lamB_.data(), *SUB = lo_.data(), *SUP = hi_.data(),
                 *DG = diag_.data();
    const idx_t S = idx_t(nB) * nAh;
    const bool singular = singular_, cyclic = cyclic_;
    const real_t shift = compat * real_t(nA) * real_t(nB); // the constant's (0,0) coefficient
    parallel_for(Range3{0, nAh, 0, nB, 0, 1}, DNS_LAMBDA(int ka, int kb, int) {
      const idx_t l = idx_t(kb) * nAh + ka;
      Cplx* d = X + l;
      real_t* cp = CP + l;
      const real_t lam = LA[ka] + LB[kb];
      if (ka == 0 && kb == 0 && singular) {
        // x_{nT-1} = 0, last equation dropped (holds by compatibility).
        for (int c = 0; c < nT; ++c) d[c * S].re -= shift;
        if (nT > 1) triSolve(d, S, cp, nT - 1, SUB, SUP, DG, lam, real_t(0), real_t(0), true);
        d[(nT - 1) * S] = Cplx{0, 0};
        return;
      }
      if (!cyclic) {
        triSolve(d, S, cp, nT, SUB, SUP, DG, lam, real_t(0), real_t(0), true);
        return;
      }
      // Cyclic: Sherman-Morrison with u = (gamma, 0, ..., alpha), v = (1, 0, ..., beta/gamma).
      const real_t alpha = SUP[nT - 1], beta = SUB[0], gamma = -(DG[0] + lam);
      const real_t adj0 = -gamma, adjL = -alpha * beta / gamma;
      // A cyclic row keeps its corner couplings out of the tridiagonal sweep.
      triSolve(d, S, cp, nT, SUB, SUP, DG, lam, adj0, adjL, true);
      real_t* z = Z + l;
      for (int c = 0; c < nT; ++c) z[c * S] = 0;
      z[0] = gamma;
      z[(nT - 1) * S] = alpha;
      triSolve(z, S, cp, nT, SUB, SUP, DG, lam, adj0, adjL, false);
      const real_t den = 1 + z[0] + beta * z[(nT - 1) * S] / gamma;
      const Cplx x0 = d[0], xl = d[(nT - 1) * S];
      const Cplx f{(x0.re + beta * xl.re / gamma) / den, (x0.im + beta * xl.im / gamma) / den};
      for (int c = 0; c < nT; ++c) {
        const real_t zc = z[c * S];
        d[c * S] = Cplx{d[c * S].re - f.re * zc, d[c * S].im - f.im * zc};
      }
    });
  }

  fft_->inverse(spec_, work_);

  // Unpack with the 1/(nA nB) normalisation; volume integral for the mean.
  const FieldView P = p.view();
  const real_t inv = 1 / (real_t(nA) * real_t(nB));
  const real_t integral = parallel_sum(cells, DNS_LAMBDA(int i, int j, int k) {
    const int c3[3] = {i, j, k};
    const real_t v = inv * W[(idx_t(c3[T]) * nB + c3[B]) * nA + c3[A]];
    P(i, j, k) = v;
    return g.vol(i, j, k) * v;
  });
  if (singular_) {
    const real_t mean = integral / vtot;
    parallel_for(cells, DNS_LAMBDA(int i, int j, int k) { P(i, j, k) -= mean; });
  }
  p.fillGhosts();

  // Residual with p's real BCs (round-off for a direct solve).
  const ConstFieldView PC = static_cast<const Field&>(p).view();
  const real_t r2 = parallel_sum(cells, DNS_LAMBDA(int i, int j, int k) {
    const real_t e = cellLaplacian(g, PC, i, j, k) - (R(i, j, k) - compat);
    return g.vol(i, j, k) * e * e;
  });
  st.residual = std::sqrt(r2 / vtot);
  st.converged = std::isfinite(double(st.residual));
  return st;
}

} // namespace dns
