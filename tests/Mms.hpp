#pragma once
// Test helpers: manufactured solutions and grid families for order-of-accuracy
// studies.
//
// Mms: phi = A + sum_t c_t prod_d sin(k_td (x_d - x0_d) + ph_td).
// On wall axes each field gets a parity matching its BC, sin (odd about both
// walls -> Dirichlet A) or cos (even -> Neumann 0), so the ghosts filled by
// fillGhosts() are exact and only the operators' truncation error is measured.
// Fields staggered along a wall axis always get Dirichlet: their Neumann rule
// sets the boundary face by a one-sided difference.

#include "bc/BoundaryConditions.hpp"
#include "fields/Field.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace dns::test {

constexpr double kPi = 3.14159265358979323846;

struct Mms {
  struct Term {
    double c, k[3], ph[3];
  };
  double A = 0;
  double x0[3] = {0, 0, 0};
  bool neumann[3] = {false, false, false}; // wall axes only
  std::vector<Term> terms;

  // n-th derivative (0, 1 or 2) along `dir`; dir = -1 for the value.
  double eval(const double x[3], int dir = -1, int n = 0) const {
    double sum = dir < 0 ? A : 0;
    for (const Term& t : terms) {
      double p = t.c;
      for (int d = 0; d < 3; ++d) {
        const double a = t.k[d] * (x[d] - x0[d]) + t.ph[d];
        const int nd = d == dir ? n : 0;
        p *= nd == 0 ? std::sin(a) : nd == 1 ? t.k[d] * std::cos(a) : -t.k[d] * t.k[d] * std::sin(a);
      }
      sum += p;
    }
    return sum;
  }
  double value(const double x[3]) const { return eval(x); }
  double d1(int d, const double x[3]) const { return eval(x, d, 1); }
  double d2(int d, const double x[3]) const { return eval(x, d, 2); }
};

// Two-term solution for a field at `loc`; `seed` varies phases, mean and parity.
inline Mms makeMms(const Grid& g, Loc loc, int seed) {
  Mms m;
  m.A = 0.3 + 0.1 * seed;
  for (int d = 0; d < 3; ++d) {
    const Axis& a = g.axis(d);
    m.x0[d] = a.x0();
    m.neumann[d] = !a.periodic() && !staggered(loc, d) && (seed + d) % 2 == 0;
  }
  for (int t = 0; t < 2; ++t) {
    Mms::Term term{1.0 / (t + 1), {}, {}};
    for (int d = 0; d < 3; ++d) {
      const Axis& a = g.axis(d);
      if (a.periodic()) {
        term.k[d] = 2 * kPi / a.length();
        term.ph[d] = 0.4 + 1.1 * t + 0.7 * d + 0.5 * seed;
      } else {
        term.k[d] = (t + 1) * kPi / a.length();
        term.ph[d] = m.neumann[d] ? kPi / 2 : 0;
      }
    }
    m.terms.push_back(term);
  }
  return m;
}

inline void setBCs(Field& f, const Mms& m) {
  for (int d = 0; d < 3; ++d)
    if (!f.grid().axis(d).periodic())
      f.setBC(d, m.neumann[d] ? BC::neumann(0) : BC::dirichlet(real_t(m.A)));
}

inline void point(const Field& f, int i, int j, int k, double x[3]) {
  x[0] = f.coord(0, i);
  x[1] = f.coord(1, j);
  x[2] = f.coord(2, k);
}

// BCs from m, active points from m, then ghosts from the BCs.
inline void setField(Field& f, const Mms& m) {
  setBCs(f, m);
  const Range3 r = f.active();
  double x[3];
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        point(f, i, j, k, x);
        f(i, j, k) = real_t(m.value(x));
      }
  f.fillGhosts();
}

// Max and mean of |f - exact(x)| over f.active().
struct Errors {
  double max = 0, mean = 0;
};

template <class F> Errors errors(const Field& f, F exact) {
  const Range3 r = f.active();
  Errors e;
  double x[3];
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        point(f, i, j, k, x);
        const double d = std::abs(double(f(i, j, k)) - exact(x));
        if (!(d <= e.max)) e.max = std::isnan(d) ? INFINITY : d;
        e.mean += d;
      }
  e.mean /= double(r.size());
  return e;
}

// ---- Grid families ------------------------------------------------------------
// Each level doubles the cells in every direction. Stretched families are
// smooth mappings under refinement (tanh with fixed beta; geometric with the
// per-cell ratio r^(1/2^level), i.e. a fixed overall ratio), so second-order
// schemes stay second order.

enum class Mesh { Uniform, Stretched };

inline const char* toString(Mesh m) { return m == Mesh::Uniform ? "uniform" : "stretched"; }

// Uniform: channel-like (x, z periodic; y walls).
// Stretched: x walls (tanh), y periodic (geometric, both ends), z walls (geometric, lower).
inline GridSpec meshSpec(Mesh mesh, int level) {
  const int r = 1 << level;
  GridSpec gs;
  if (mesh == Mesh::Uniform) {
    gs.x = {16 * r, 0.0, 2.0, {}, true};
    gs.y = {12 * r, -1.0, 1.0, {}, false};
    gs.z = {8 * r, 0.0, 1.5, {}, true};
  } else {
    gs.x = {16 * r, 0.0, 2.0, {StretchType::Tanh, Cluster::Both, 2.0, 1.0}, false};
    gs.y = {12 * r, -1.0, 1.0,
            {StretchType::Geometric, Cluster::Both, 2.0, std::pow(1.2, 1.0 / r)}, true};
    gs.z = {8 * r, 0.0, 1.5,
            {StretchType::Geometric, Cluster::Lower, 2.0, std::pow(1.15, 1.0 / r)}, false};
  }
  return gs;
}

// Refinement levels [kFirstLevel, kLevels): single precision drops the
// coarsest one rather than adding a finer one, where round-off (~eps/h^2 for
// the Laplacian) would swamp the truncation error.
constexpr int kFirstLevel = sizeof(real_t) == 8 ? 0 : 1;
constexpr int kLevels = 3;

// Observed orders log2(e[l] / e[l+1]) of both norms on the finest pair; prints
// the errors and every order on one line.
struct Orders {
  double max, mean;
};

inline Orders convergence(const std::string& label, const std::vector<Errors>& e) {
  std::string line = label + ":";
  char buf[64];
  Orders o{0, 0};
  for (int norm = 0; norm < 2; ++norm) {
    line += norm == 0 ? "  max" : "  mean";
    for (const Errors& v : e) {
      std::snprintf(buf, sizeof buf, " %.2e", norm == 0 ? v.max : v.mean);
      line += buf;
    }
    line += " (";
    for (size_t l = 0; l + 1 < e.size(); ++l) {
      const double q = norm == 0 ? std::log2(e[l].max / e[l + 1].max)
                                 : std::log2(e[l].mean / e[l + 1].mean);
      (norm == 0 ? o.max : o.mean) = q;
      std::snprintf(buf, sizeof buf, l ? " %.2f" : "%.2f", q);
      line += buf;
    }
    line += ")";
  }
  std::printf("  %s\n", line.c_str());
  return o;
}

// Mean-norm order must match p; the max norm may lag (pre-asymptotic on
// stretched grids) and is held to pMax, which is lower where the local
// truncation error is known to drop (see operators/Operators.hpp).
inline void expectOrder(const Orders& o, double p, double pMax) {
  EXPECT_GT(o.mean, p - 0.2);
  EXPECT_LT(o.mean, p + 0.4);
  EXPECT_GT(o.max, pMax - 0.4);
  EXPECT_LT(o.max, p + 0.4);
}
inline void expectOrder(const Orders& o, double p) { expectOrder(o, p, p); }

} // namespace dns::test
