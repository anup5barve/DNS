#include "bc/BoundaryConditions.hpp"

#include <stdexcept>
#include <string>

namespace dns {

namespace bcimpl {
// Named (not anonymous): encloses CUDA extended lambdas (core/Backend.hpp).

// Kernel-side BC: NoSlip is folded into Dirichlet.
enum Kind : int { kPeriodic, kDirichlet, kNeumann };

struct LineBC {
  int kind;
  real_t g;
};

LineBC lineBC(const BC& b, int stag) {
  switch (b.type) {
  case BCType::Periodic: return {kPeriodic, 0};
  case BCType::Dirichlet: return {kDirichlet, b.value};
  case BCType::Neumann: return {kNeumann, b.value};
  case BCType::NoSlip: return {kDirichlet, stag ? real_t(0) : b.value};
  case BCType::Unset: break;
  }
  throw std::logic_error("lineBC: unset BC");
}

DNS_INLINE int wrap(int c, int n) { return ((c % n) + n) % n; }

// Fills the ghosts of one grid line along direction d. L points at index 0,
// s is the stride along d, n the number of cells along d.
DNS_INLINE void fillLine(real_t* L, idx_t s, int n, int ng, int stag, const AxisView& a,
                         LineBC lo, LineBC hi) {
  auto at = [=](int c) -> real_t& { return L[idx_t(c) * s]; };

  if (lo.kind == kPeriodic) { // hi is periodic too (validated)
    for (int c = -ng; c < 0; ++c) at(c) = at(wrap(c, n));
    for (int c = n; c < n + stag + ng; ++c) at(c) = at(wrap(c, n));
    return;
  }

  if (stag) {
    // Boundary faces first: the ghost rules below may read them when n == ng.
    at(0) = lo.kind == kDirichlet ? lo.g : at(1) - lo.g * a.dx(0);
    at(n) = hi.kind == kDirichlet ? hi.g : at(n - 1) + hi.g * a.dx(n - 1);
    for (int m = 1; m <= ng; ++m) {
      at(-m) = lo.kind == kDirichlet ? 2 * lo.g - at(m)
                                     : at(m) - lo.g * (a.xf(m) - a.xf(-m));
      at(n + m) = hi.kind == kDirichlet ? 2 * hi.g - at(n - m)
                                        : at(n - m) + hi.g * (a.xf(n + m) - a.xf(n - m));
    }
  } else {
    for (int m = 0; m < ng; ++m) {
      at(-1 - m) = lo.kind == kDirichlet ? 2 * lo.g - at(m)
                                         : at(m) - lo.g * (a.xc(m) - a.xc(-1 - m));
      at(n + m) = hi.kind == kDirichlet ? 2 * hi.g - at(n - 1 - m)
                                        : at(n - 1 - m) + hi.g * (a.xc(n + m) - a.xc(n - 1 - m));
    }
  }
}

// Fills `ng` ghost layers along d over the transverse range extended by `ng`.
void fillDirection(Field& f, int d, int ng) {
  const Axis& ax = f.grid().axis(d);
  const AxisView a = ax.view();
  const int n = ax.n(), stag = f.stag(d);
  const LineBC lo = lineBC(f.bc()(d, Side::Lo), stag);
  const LineBC hi = lineBC(f.bc()(d, Side::Hi), stag);
  const FieldView v = f.view();
  const idx_t s = d == 0 ? 1 : d == 1 ? v.sj : v.sk;

  // One line per point of the transverse plane (ng ghosts included); index 0 along d.
  Range3 r = f.interior();
  r.i0 -= ng, r.j0 -= ng, r.k0 -= ng;
  r.i1 += ng, r.j1 += ng, r.k1 += ng;
  if (d == 0) { r.i0 = 0; r.i1 = 1; }
  if (d == 1) { r.j0 = 0; r.j1 = 1; }
  if (d == 2) { r.k0 = 0; r.k1 = 1; }

  parallel_for(r, DNS_LAMBDA(int i, int j, int k) {
    fillLine(v.p + v.offset(i, j, k), s, n, ng, stag, a, lo, hi);
  });
}

const char* sideName(int d, Side s) {
  static const char* names[3][2] = {{"x-lo", "x-hi"}, {"y-lo", "y-hi"}, {"z-lo", "z-hi"}};
  return names[d][int(s)];
}

} // namespace bcimpl

using namespace bcimpl;

void validateBCs(const Field& f) {
  for (int d = 0; d < 3; ++d) {
    const Axis& ax = f.grid().axis(d);
    for (Side s : {Side::Lo, Side::Hi}) {
      const BCType t = f.bc()(d, s).type;
      auto fail = [&](const std::string& why) {
        throw std::invalid_argument("field '" + f.name() + "', " + sideName(d, s) + " (" +
                                    toString(t) + "): " + why);
      };
      if (t == BCType::Unset) fail("BC not set");
      if (ax.periodic() != (t == BCType::Periodic))
        fail(ax.periodic() ? "grid axis is periodic" : "grid axis is not periodic");
      if (t == BCType::NoSlip && f.loc() == Loc::Cell) fail("noslip needs a velocity component");
      if (!ax.periodic() && ax.n() < f.ng())
        fail("wall direction needs n >= ng (n=" + std::to_string(ax.n()) +
             ", ng=" + std::to_string(f.ng()) + ")");
    }
  }
}

void fillGhosts(Field& f) { fillGhosts(f, f.ng()); }

void fillGhosts(Field& f, int layers) {
  if (layers < 0 || layers > f.ng())
    throw std::invalid_argument("fillGhosts: layers must be in [0, ng]");
  validateBCs(f);
  for (int d = 0; d < 3; ++d) fillDirection(f, d, layers);
}

void setNoSlipWall(Field& u, Field& v, Field& w, int d, Side s,
                   std::array<real_t, 3> wallVelocity) {
  Field* c[3] = {&u, &v, &w};
  for (int m = 0; m < 3; ++m) {
    if (c[m]->loc() != Loc(int(Loc::FaceX) + m))
      throw std::invalid_argument("setNoSlipWall: '" + c[m]->name() + "' is not on " +
                                  toString(Loc(int(Loc::FaceX) + m)));
    c[m]->setBC(d, s, BC::noSlip(m == d ? real_t(0) : wallVelocity[m]));
  }
}

} // namespace dns
