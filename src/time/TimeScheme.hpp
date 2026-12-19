#pragma once
// Explicit Runge-Kutta schemes in Williamson's low-storage (2N) form: two
// registers per state field, the state u and the increment q. For stages
// k = 0 .. s-1, starting from time t:
//
//   q = A_k q + dt F(u, t + C_k dt)        (A_0 = 0)
//   u = u + B_k q
//
//   RK2 : Heun / SSP-RK2                   A = (0, -1)              B = (1, 1/2)
//   RK3 : Williamson (1980), 3rd order     A = (0, -5/9, -153/128)  B = (1/3, 15/16, 8/15)
//
// F is only ever added into q (q += dt F), which matches the Assign::Add mode
// of the operators. Wray's RK3 (gamma/zeta form) is not expressible in 2N form
// and would need a third register; every 3-stage 3rd-order method has the same
// linear stability polynomial, so the dt limits are those of Wray's scheme.
//
// Linear stability boundaries of dt*lambda (used by stableDt()):
//   realStability : negative real axis (diffusion), |z| up to this is stable
//   imagStability : imaginary axis (central advection); RK2 has none - it is
//                   weakly unstable there and relies on viscosity/upwinding.
//
// Runtime selection: dispatchTimeScheme(TimeScheme, f) calls f with an instance
// of the scheme type (same pattern as dispatchScheme for advection).

#include "core/Types.hpp"

#include <stdexcept>
#include <string>

namespace dns {

enum class TimeScheme { RK2, RK3 };

TimeScheme timeSchemeFromString(const std::string& name); // rk2 | rk3
const char* toString(TimeScheme s);

namespace rk {

struct RK2 {
  static constexpr int stages = 2;
  static constexpr real_t A[2] = {0, -1};
  static constexpr real_t B[2] = {1, real_t(0.5)};
  static constexpr real_t C[2] = {0, 1};
  static constexpr real_t realStability = 2;
  static constexpr real_t imagStability = 0;
};

struct RK3 {
  static constexpr int stages = 3;
  static constexpr real_t A[3] = {0, real_t(-5.0 / 9.0), real_t(-153.0 / 128.0)};
  static constexpr real_t B[3] = {real_t(1.0 / 3.0), real_t(15.0 / 16.0), real_t(8.0 / 15.0)};
  static constexpr real_t C[3] = {0, real_t(1.0 / 3.0), real_t(0.75)};
  static constexpr real_t realStability = real_t(2.5127453266183286);
  static constexpr real_t imagStability = real_t(1.7320508075688772); // sqrt(3)
};

} // namespace rk

template <class F> decltype(auto) dispatchTimeScheme(TimeScheme s, F&& f) {
  switch (s) {
  case TimeScheme::RK2: return f(rk::RK2{});
  case TimeScheme::RK3: return f(rk::RK3{});
  }
  throw std::invalid_argument("dispatchTimeScheme: invalid TimeScheme");
}

} // namespace dns
