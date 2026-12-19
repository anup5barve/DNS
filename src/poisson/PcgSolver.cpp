#include "poisson/PcgSolver.hpp"

#include "bc/BoundaryConditions.hpp"
#include "operators/Operators.hpp"

#include <algorithm>
#include <cmath>

namespace dns {

namespace pcgimpl {
// Named (not anonymous): Pair is a kernel template argument (core/Backend.hpp).

// (A q)(i,j,k) = -V lap(q), with q's ghosts filled. Same stencil as laplacian().
DNS_INLINE real_t negVolLap(const GridView& g, const FieldView& Q, int i, int j, int k) {
  const int p[3] = {i, j, k};
  const real_t* q = &Q(i, j, k);
  const real_t vol = g.vol(i, j, k);
  real_t sum = 0;
  for (int d = 0; d < 3; ++d) {
    const AxisView a = g.axis(d);
    const idx_t s = Q.stride(d);
    const int c = p[d];
    sum += vol / a.dx(c) * ((q[0] - q[s]) / a.dxf(c + 1) + (q[0] - q[-s]) / a.dxf(c));
  }
  return sum;
}

struct Pair {
  real_t a, b;
};
struct SumPair {
  static constexpr Pair identity() { return {0, 0}; }
  DNS_INLINE Pair operator()(Pair x, Pair y) const { return {x.a + y.a, x.b + y.b}; }
};

} // namespace pcgimpl

using namespace pcgimpl;

PcgSolver::PcgSolver(const Grid& grid, const PoissonOptions& opt)
    : grid_(&grid), opt_(opt), r_(grid, "pcg_r", Loc::Cell), z_(grid, "pcg_z", Loc::Cell),
      d_(grid, "pcg_d", Loc::Cell), Ad_(grid, "pcg_Ad", Loc::Cell),
      invDiag_(grid, "pcg_invdiag", Loc::Cell) {}

PoissonStats PcgSolver::solve(Field& p, const Field& rhs) {
  detail::requireLoc(p, Loc::Cell, *grid_, "PcgSolver::solve");
  detail::requireLoc(rhs, Loc::Cell, *grid_, "PcgSolver::solve");
  detail::requireDistinct(rhs, p, "PcgSolver::solve");
  validateBCs(p);

  PoissonStats st;
  st.singular = isSingular(p.bc());

  // The correction's ghosts follow the homogeneous version of p's BCs.
  int n[3], per[3], dirLo[3], dirHi[3];
  for (int d = 0; d < 3; ++d) {
    for (Side s : {Side::Lo, Side::Hi}) {
      BC b = p.bc()(d, s);
      b.value = 0;
      d_.setBC(d, s, b);
    }
    n[d] = grid_->axis(d).n();
    per[d] = grid_->axis(d).periodic();
    dirLo[d] = p.bc()(d, Side::Lo).type == BCType::Dirichlet;
    dirHi[d] = p.bc()(d, Side::Hi).type == BCType::Dirichlet;
  }

  const GridView g = grid_->view();
  const Range3 cells = grid_->cells();
  const real_t vtot = real_t(grid_->volume());
  const FieldView P = p.view(), R = r_.view(), Z = z_.view(), D = d_.view(), AD = Ad_.view(),
                  M = invDiag_.view();
  const ConstFieldView B = rhs.view();

  // Jacobi preconditioner: 1 / diag(A). A wall face contributes nothing for
  // Neumann (ghost = interior) and twice its coupling for Dirichlet (ghost =
  // -interior); a periodic axis with one cell couples a cell to itself.
  parallel_for(cells, DNS_LAMBDA(int i, int j, int k) {
    const int c3[3] = {i, j, k};
    const real_t vol = g.vol(i, j, k);
    real_t diag = 0;
    for (int d = 0; d < 3; ++d) {
      const AxisView a = g.axis(d);
      const int c = c3[d];
      const real_t lo = vol / (a.dx(c) * a.dxf(c)), hi = vol / (a.dx(c) * a.dxf(c + 1));
      if (per[d]) {
        if (n[d] > 1) diag += lo + hi;
      } else {
        diag += c == 0 ? (dirLo[d] ? 2 * lo : 0) : lo;
        diag += c == n[d] - 1 ? (dirHi[d] ? 2 * hi : 0) : hi;
      }
    }
    M(i, j, k) = diag > 0 ? 1 / diag : 0;
  });

  // Initial residual r = -V rhs - A p, with p's real BCs.
  p.fillGhosts(1);
  const Pair s0 = parallel_reduce(cells, SumPair{}, DNS_LAMBDA(int i, int j, int k) {
    const real_t vol = g.vol(i, j, k), b = B(i, j, k);
    const real_t r = -vol * b - negVolLap(g, P, i, j, k);
    R(i, j, k) = r;
    return Pair{r, vol * b * b};
  });
  const real_t rhsNorm = std::sqrt(s0.b / vtot);

  // Singular: solve lap(p) = rhs - c with c making r sum to zero.
  const real_t compat = st.singular ? -s0.a / vtot : real_t(0);
  st.compatibility = compat;
  const Pair s1 = parallel_reduce(cells, SumPair{}, DNS_LAMBDA(int i, int j, int k) {
    const real_t vol = g.vol(i, j, k);
    const real_t r = R(i, j, k) + vol * compat;
    const real_t z = M(i, j, k) * r;
    R(i, j, k) = r;
    Z(i, j, k) = z;
    D(i, j, k) = z;
    return Pair{r * z, r * r / vol};
  });

  real_t rz = s1.a;
  st.residual0 = st.residual = std::sqrt(s1.b / vtot);
  const real_t ref = rhsNorm > 0 ? rhsNorm : st.residual0;
  const real_t tol = std::max(opt_.rtol * ref, opt_.atol);
  st.converged = st.residual <= tol;

  while (!st.converged && st.iterations < opt_.maxIter) {
    d_.fillGhosts(1); // the stencil reads one layer
    const real_t dAd = parallel_sum(cells, DNS_LAMBDA(int i, int j, int k) {
      const real_t ad = negVolLap(g, D, i, j, k);
      AD(i, j, k) = ad;
      return D(i, j, k) * ad;
    });
    if (!(dAd > 0)) break; // breakdown: A not SPD on d (bad BCs) or NaN

    const real_t alpha = rz / dAd;
    const Pair s = parallel_reduce(cells, SumPair{}, DNS_LAMBDA(int i, int j, int k) {
      P(i, j, k) += alpha * D(i, j, k);
      const real_t r = R(i, j, k) - alpha * AD(i, j, k);
      const real_t z = M(i, j, k) * r;
      R(i, j, k) = r;
      Z(i, j, k) = z;
      return Pair{r * z, r * r / g.vol(i, j, k)};
    });
    ++st.iterations;
    st.residual = std::sqrt(s.b / vtot);
    st.converged = st.residual <= tol;
    if (st.converged) break;

    const real_t beta = s.a / rz;
    rz = s.a;
    parallel_for(cells, DNS_LAMBDA(int i, int j, int k) {
      D(i, j, k) = Z(i, j, k) + beta * D(i, j, k);
    });
  }

  if (st.singular) {
    const real_t mean = parallel_sum(cells, DNS_LAMBDA(int i, int j, int k) {
                          return g.vol(i, j, k) * P(i, j, k);
                        }) / vtot;
    parallel_for(cells, DNS_LAMBDA(int i, int j, int k) { P(i, j, k) -= mean; });
  }
  p.fillGhosts();
  return st;
}

} // namespace dns
