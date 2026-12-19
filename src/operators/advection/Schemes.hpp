#pragma once
// Advection schemes: interpolation of the transported quantity to a flux point.
//
// The flux point xq lies between transported points m-1 and m along one
// direction. q points at point m, s is the stride along that direction, X[m]
// is the coordinate of point m (cell centres or faces) and vel the advecting
// velocity at xq, whose sign picks the upwind side.
//
//   Central2 : linear between m-1 and m                       2nd order
//   Upwind1  : the upwind point                               1st order
//   QUICK    : quadratic through m-1, m and the next upwind   3rd order
//              point (m-2 if vel >= 0, else m+1)
//
// Weights come from the actual coordinates, so the orders hold on stretched
// grids. `ghosts` is the number of ghost layers the advection stencil needs.
//
// Runtime selection: dispatchScheme(AdvectionScheme, f) calls f with an
// instance of the matching scheme type, so kernels are instantiated per scheme
// and contain no runtime branching on it.

#include "core/Types.hpp"

#include <stdexcept>
#include <string>

namespace dns {

enum class AdvectionScheme { Central2, Upwind1, QUICK };

AdvectionScheme advectionSchemeFromString(const std::string& name); // central2 | upwind1 | quick
const char* toString(AdvectionScheme s);

namespace scheme {

struct Central2 {
  static constexpr int ghosts = 1;
  DNS_INLINE static real_t interp(const real_t* q, idx_t s, const real_t* X, int m, real_t xq,
                                  real_t /*vel*/) {
    const real_t t = (xq - X[m - 1]) / (X[m] - X[m - 1]);
    return q[-s] + t * (q[0] - q[-s]);
  }
};

struct Upwind1 {
  static constexpr int ghosts = 1;
  DNS_INLINE static real_t interp(const real_t* q, idx_t s, const real_t* /*X*/, int /*m*/,
                                  real_t /*xq*/, real_t vel) {
    return vel >= 0 ? q[-s] : q[0];
  }
};

struct Quick {
  static constexpr int ghosts = 2;
  DNS_INLINE static real_t interp(const real_t* q, idx_t s, const real_t* X, int m, real_t xq,
                                  real_t vel) {
    const int o = vel >= 0 ? -2 : 1; // far upwind point, relative to m
    const real_t xa = X[m - 1], xb = X[m], xc = X[m + o];
    const real_t wa = (xq - xb) * (xq - xc) / ((xa - xb) * (xa - xc));
    const real_t wb = (xq - xa) * (xq - xc) / ((xb - xa) * (xb - xc));
    const real_t wc = (xq - xa) * (xq - xb) / ((xc - xa) * (xc - xb));
    return wa * q[-s] + wb * q[0] + wc * q[o * s];
  }
};

} // namespace scheme

template <class F> decltype(auto) dispatchScheme(AdvectionScheme s, F&& f) {
  switch (s) {
  case AdvectionScheme::Central2: return f(scheme::Central2{});
  case AdvectionScheme::Upwind1: return f(scheme::Upwind1{});
  case AdvectionScheme::QUICK: return f(scheme::Quick{});
  }
  throw std::invalid_argument("dispatchScheme: invalid AdvectionScheme");
}

inline int ghostsNeeded(AdvectionScheme s) {
  return dispatchScheme(s, [](auto sch) { return decltype(sch)::ghosts; });
}

} // namespace dns
