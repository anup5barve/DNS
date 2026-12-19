#include "operators/advection/Advection.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

namespace dns {

namespace advimpl {
// Named (not anonymous): encloses CUDA extended lambdas (core/Backend.hpp).

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  return s;
}

// d(u_d phi)/dx_d at point (i,j,k) of phi. e is the direction along which phi
// is staggered (-1 for cell-centred phi); U is the velocity component u_d.
template <class S>
DNS_INLINE real_t fluxDifference(int d, int e, int i, int j, int k, const ConstFieldView& Q,
                                 const ConstFieldView& U, const GridView& g) {
  const AxisView a = g.axis(d);
  const int p = d == 0 ? i : d == 1 ? j : k;
  const bool sd = d == e;
  const idx_t sq = Q.stride(d), su = U.stride(d);
  const real_t* q = &Q(i, j, k);
  const real_t* u = &U(i, j, k);

  // u_d at offset o along d, interpolated along e != d onto phi's face there.
  idx_t se = 0;
  real_t we = 1;
  if (e >= 0 && !sd) {
    const AxisView b = g.axis(e);
    const int pe = e == 0 ? i : e == 1 ? j : k;
    se = U.stride(e);
    we = (b.xf(pe) - b.xc(pe - 1)) / b.dxf(pe);
  }
  auto vel = [=](int o) {
    const real_t* x = u + o * su;
    return we * x[0] + (1 - we) * x[-se];
  };

  // Flux h = 0, 1 lies between phi points m-1 and m, m = p + h.
  const real_t* X = sd ? a.xf_ : a.xc_;
  real_t F[2];
  for (int h = 0; h < 2; ++h) {
    const int m = p + h;
    const real_t vm = sd ? real_t(0.5) * (vel(h - 1) + vel(h)) : vel(h);
    const real_t xq = sd ? a.xc(m - 1) : a.xf(m);
    F[h] = vm * S::interp(q + h * sq, sq, X, m, xq, vm);
  }
  return (F[1] - F[0]) / (sd ? a.dxf(p) : a.dx(p));
}

template <class S>
void advectionT(const Field& u, const Field& v, const Field& w, const Field& phi, Field& out,
                real_t scale, bool add) {
  const GridView g = phi.grid().view();
  const ConstFieldView Q = phi.view(), U0 = u.view(), U1 = v.view(), U2 = w.view();
  const int e = phi.loc() == Loc::Cell ? -1 : int(phi.loc()) - int(Loc::FaceX);
  const FieldView o = out.view();
  parallel_for(out.active(), DNS_LAMBDA(int i, int j, int k) {
    const real_t sum = fluxDifference<S>(0, e, i, j, k, Q, U0, g) +
                       fluxDifference<S>(1, e, i, j, k, Q, U1, g) +
                       fluxDifference<S>(2, e, i, j, k, Q, U2, g);
    detail::store(o(i, j, k), scale * sum, add);
  });
}

} // namespace advimpl

using namespace advimpl;

AdvectionScheme advectionSchemeFromString(const std::string& name) {
  const std::string s = lower(name);
  if (s == "central2" || s == "central") return AdvectionScheme::Central2;
  if (s == "upwind1" || s == "upwind") return AdvectionScheme::Upwind1;
  if (s == "quick") return AdvectionScheme::QUICK;
  throw std::invalid_argument("unknown advection scheme '" + name + "' (central2|upwind1|quick)");
}

const char* toString(AdvectionScheme s) {
  switch (s) {
  case AdvectionScheme::Central2: return "central2";
  case AdvectionScheme::Upwind1: return "upwind1";
  case AdvectionScheme::QUICK: return "quick";
  }
  return "?";
}

void advection(AdvectionScheme scheme, const Field& u, const Field& v, const Field& w,
               const Field& phi, Field& out, real_t scale, Assign mode) {
  const Grid& grid = phi.grid();
  detail::requireLoc(u, Loc::FaceX, grid, "advection");
  detail::requireLoc(v, Loc::FaceY, grid, "advection");
  detail::requireLoc(w, Loc::FaceZ, grid, "advection");
  detail::requireLoc(out, phi.loc(), grid, "advection");
  for (const Field* f : {&u, &v, &w, &phi}) detail::requireDistinct(*f, out, "advection");
  if (grid.ng() < ghostsNeeded(scheme))
    throw std::invalid_argument(std::string("advection: ") + toString(scheme) + " needs " +
                                std::to_string(ghostsNeeded(scheme)) + " ghost layers");

  dispatchScheme(scheme, [&](auto s) {
    advectionT<decltype(s)>(u, v, w, phi, out, scale, mode == Assign::Add);
  });
}

} // namespace dns
