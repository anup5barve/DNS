#include "cases/FlowCase.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace dns {

// Turbulent channel initial condition, evaluated in kernels (named namespace:
// encloses CUDA extended lambdas, see core/Backend.hpp).
namespace chanimpl {

constexpr int kMaxModes = 32;

// Oblique waves of the vector potential psi_m = g(eta) sin(theta_m) a_m,
// theta_m = kx_m (x - x0) + kz_m (z - z0) + phase_m.
struct Modes {
  int n = 0;
  double kx[kMaxModes], kz[kMaxModes], phase[kMaxModes], ax[kMaxModes], ay[kMaxModes],
      az[kMaxModes];
};

struct Params {
  double x0, z0, yMid, h, uTau, nu;
};

// Reichardt's law of the wall at the distance from the nearer wall.
DNS_INLINE double meanVelocity(const Params& P, double y) {
  const double eta = (y - P.yMid) / P.h;
  const double d = P.h * (1 - (eta < 0 ? -eta : eta));
  const double yp = (d > 0 ? d : 0) * P.uTau / P.nu;
  return P.uTau *
         (log(1 + 0.41 * yp) / 0.41 + 7.8 * (1 - exp(-yp / 11) - yp / 11 * exp(-yp / 3)));
}

// Component d of curl(psi), psi = (1 - eta^2)^2 sum_m a_m sin(theta_m): zero
// at the walls (g and dg/dy vanish there) and exactly divergence-free.
DNS_INLINE double fluctuation(const Modes& M, const Params& P, int d, double x, double y,
                              double z) {
  const double eta = (y - P.yMid) / P.h;
  if (eta <= -1 || eta >= 1) return 0;
  const double s = 1 - eta * eta, g = s * s, gy = -4 * eta * s / P.h; // g, dg/dy
  double r = 0;
  for (int m = 0; m < M.n; ++m) {
    const double th = M.kx[m] * (x - P.x0) + M.kz[m] * (z - P.z0) + M.phase[m];
    const double sn = sin(th), cs = cos(th);
    if (d == 0) r += M.az[m] * gy * sn - M.ay[m] * g * M.kz[m] * cs;
    else if (d == 1) r += g * (M.ax[m] * M.kz[m] - M.az[m] * M.kx[m]) * cs;
    else r += M.ay[m] * g * M.kx[m] * cs - M.ax[m] * gy * sn;
  }
  return r;
}

// sum over f.active() of dV * fluctuation_d^2.
real_t fluctuationSquareSum(const Field& f, int d, const Modes M, const Params P) {
  const GridView g = f.grid().view();
  const int sx = f.stag(0), sy = f.stag(1), sz = f.stag(2);
  return parallel_sum(f.active(), DNS_LAMBDA(int i, int j, int k) {
    const double x = sx ? g.x.xf(i) : g.x.xc(i);
    const double y = sy ? g.y.xf(j) : g.y.xc(j);
    const double z = sz ? g.z.xf(k) : g.z.xc(k);
    const double e = fluctuation(M, P, d, x, y, z);
    const real_t dV = (sx ? g.x.dxf(i) : g.x.dx(i)) * (sy ? g.y.dxf(j) : g.y.dx(j)) *
                      (sz ? g.z.dxf(k) : g.z.dx(k));
    return dV * real_t(e * e);
  });
}

// f = mean (u only) + scale * fluctuation over f.active().
void setVelocity(Field& f, int d, const Modes M, const Params P, double scale) {
  const GridView g = f.grid().view();
  const FieldView F = f.view();
  const int sx = f.stag(0), sy = f.stag(1), sz = f.stag(2);
  parallel_for(f.active(), DNS_LAMBDA(int i, int j, int k) {
    const double x = sx ? g.x.xf(i) : g.x.xc(i);
    const double y = sy ? g.y.xf(j) : g.y.xc(j);
    const double z = sz ? g.z.xf(k) : g.z.xc(k);
    const double mean = d == 0 ? meanVelocity(P, y) : 0.0;
    F(i, j, k) = real_t(mean + scale * fluctuation(M, P, d, x, y, z));
  });
}

} // namespace chanimpl

namespace {

constexpr double kPi = 3.14159265358979323846;

void requirePeriodic(const Grid& g, int d, const std::string& name) {
  if (!g.axis(d).periodic())
    throw std::invalid_argument(name + ": axis " + "xyz"[d] + " must be periodic");
}

class TaylorGreen2D final : public FlowCase {
public:
  TaylorGreen2D(const Grid& g, double nu, double U, int a, int b, const double c[3])
      : nu_(nu), U_(U), a_(a), b_(b) {
    for (int d = 0; d < 3; ++d) {
      x0_[d] = g.axis(d).x0();
      c_[d] = c[d];
    }
    ka_ = 2 * kPi / g.axis(a).length();
    kb_ = 2 * kPi / g.axis(b).length();
  }
  const char* name() const override { return "taylor_green_2d"; }
  bool hasExactSolution() const override { return true; }

  double velocity(int d, const double x[3], double t) const override {
    const double xa = x[a_] - x0_[a_] - c_[a_] * t, xb = x[b_] - x0_[b_] - c_[b_] * t;
    const double F = std::exp(-nu_ * (ka_ * ka_ + kb_ * kb_) * t);
    if (d == a_) return c_[d] + U_ * std::sin(ka_ * xa) * std::cos(kb_ * xb) * F;
    if (d == b_) return c_[d] - U_ * (ka_ / kb_) * std::cos(ka_ * xa) * std::sin(kb_ * xb) * F;
    return c_[d];
  }

  double kineticEnergy(double t) const override {
    const double F = std::exp(-nu_ * (ka_ * ka_ + kb_ * kb_) * t);
    const double r = ka_ / kb_;
    return 0.5 * (c_[0] * c_[0] + c_[1] * c_[1] + c_[2] * c_[2]) +
           0.125 * U_ * U_ * (1 + r * r) * F * F;
  }

private:
  double nu_, U_, ka_, kb_, x0_[3], c_[3];
  int a_, b_;
};

class TaylorGreen3D final : public FlowCase {
public:
  TaylorGreen3D(const Grid& g, double U) : U_(U) {
    for (int d = 0; d < 3; ++d) {
      x0_[d] = g.axis(d).x0();
      k_[d] = 2 * kPi / g.axis(d).length();
    }
  }
  const char* name() const override { return "taylor_green_3d"; }
  bool hasExactSolution() const override { return false; }

  double velocity(int d, const double x[3], double /*t*/) const override {
    double s[3], c[3];
    for (int e = 0; e < 3; ++e) {
      s[e] = std::sin(k_[e] * (x[e] - x0_[e]));
      c[e] = std::cos(k_[e] * (x[e] - x0_[e]));
    }
    if (d == 0) return U_ * s[0] * c[1] * c[2];
    if (d == 1) return -U_ * (k_[0] / k_[1]) * c[0] * s[1] * c[2];
    return 0;
  }

  double kineticEnergy(double) const override { return std::numeric_limits<double>::quiet_NaN(); }

private:
  double U_, x0_[3], k_[3];
};

class Abc final : public FlowCase {
public:
  Abc(const Grid& g, double nu, double A, double B, double C) : nu_(nu), A_(A), B_(B), C_(C) {
    for (int d = 0; d < 3; ++d) x0_[d] = g.axis(d).x0();
    k_ = 2 * kPi / g.x().length();
  }
  const char* name() const override { return "abc"; }
  bool hasExactSolution() const override { return true; }

  double velocity(int d, const double x[3], double t) const override {
    const double F = std::exp(-nu_ * k_ * k_ * t);
    const double X = k_ * (x[0] - x0_[0]), Y = k_ * (x[1] - x0_[1]), Z = k_ * (x[2] - x0_[2]);
    if (d == 0) return (A_ * std::sin(Z) + C_ * std::cos(Y)) * F;
    if (d == 1) return (B_ * std::sin(X) + A_ * std::cos(Z)) * F;
    return (C_ * std::sin(Y) + B_ * std::cos(X)) * F;
  }

  double kineticEnergy(double t) const override {
    const double F = std::exp(-nu_ * k_ * k_ * t);
    return 0.5 * (A_ * A_ + B_ * B_ + C_ * C_) * F * F;
  }

private:
  double nu_, A_, B_, C_, k_, x0_[3];
};

void requireWall(const Grid& g, int d, const std::string& name) {
  if (g.axis(d).periodic())
    throw std::invalid_argument(name + ": axis " + "xyz"[d] + " must be a wall (periodic_" +
                                "xyz"[d] + " = false)");
}

// Plane Poiseuille flow in x between walls y = y0, y1 (see FlowCase.hpp).
class Poiseuille final : public FlowCase {
public:
  Poiseuille(const Grid& g, double nu, double U, bool fromRest)
      : nu_(nu), U_(U), fromRest_(fromRest) {
    h_ = 0.5 * g.y().length();
    yMid_ = g.y().x0() + h_;
  }
  const char* name() const override { return "poiseuille"; }
  bool hasExactSolution() const override { return true; }

  double velocity(int d, const double x[3], double t) const override {
    if (d != 0) return 0;
    const double eta = (x[1] - yMid_) / h_;
    const double steady = U_ * (1 - eta * eta);
    if (!fromRest_) return steady;
    if (t <= 0) return 0;
    // Transient: -U sum a_n e_n cos(k_n eta); terms with k_n^2 tau > 40 are < 1e-17.
    const double tau = nu_ * t / (h_ * h_);
    double s = 0;
    for (int n = 0; n < 100000; ++n) {
      const double k = (2 * n + 1) * kPi / 2, e = k * k * tau;
      if (e > 40) break;
      s += coefficient(n, k) * std::exp(-e) * std::cos(k * eta);
    }
    return steady - U_ * s;
  }

  // Parseval: mean over the channel of u^2 = U^2/2 sum a_n^2 (1 - e_n)^2.
  double kineticEnergy(double t) const override {
    if (!fromRest_) return U_ * U_ * 4.0 / 15.0;
    const double tau = nu_ * std::max(t, 0.0) / (h_ * h_);
    double s = 0;
    for (int n = 0;; ++n) {
      const double k = (2 * n + 1) * kPi / 2, a = coefficient(n, k);
      if (a * a < 1e-22) break;
      const double g = 1 - std::exp(-k * k * tau);
      s += a * a * g * g;
    }
    return 0.25 * U_ * U_ * s;
  }

  std::array<double, 3> bodyForce() const override { return {2 * nu_ * U_ / (h_ * h_), 0, 0}; }

private:
  static double coefficient(int n, double k) { return (n % 2 ? -4.0 : 4.0) / (k * k * k); }
  double nu_, U_, h_, yMid_;
  bool fromRest_;
};

// Turbulent channel at fixed Re_tau (see FlowCase.hpp).
class TurbulentChannel final : public FlowCase {
public:
  TurbulentChannel(const Grid& g, double nu, double uTau, double amplitude, int modes,
                   std::uint32_t seed)
      : amplitude_(amplitude) {
    P_.x0 = g.x().x0();
    P_.z0 = g.z().x0();
    P_.h = 0.5 * g.y().length();
    P_.yMid = g.y().x0() + P_.h;
    P_.uTau = uTau;
    P_.nu = nu;

    // Fundamentals 1..4 in x, -8..8 in z, kept below the Nyquist mode of the
    // grid so every wave has zero plane mean on it.
    std::mt19937 rng(seed);
    const auto uniform = [&] { return double(rng()) / 4294967296.0; }; // [0, 1), portable
    const int mMax = std::min(4, (g.nx() - 1) / 2), nMax = std::min(8, (g.nz() - 1) / 2);
    const double Lx = g.x().length(), Lz = g.z().length();
    M_.n = modes;
    for (int m = 0; m < modes; ++m) {
      const int mx = mMax > 0 ? 1 + int(rng() % unsigned(mMax)) : 0;
      const int nz = int(rng() % unsigned(2 * nMax + 1)) - nMax;
      M_.kx[m] = 2 * kPi * mx / Lx;
      M_.kz[m] = 2 * kPi * nz / Lz;
      M_.phase[m] = 2 * kPi * uniform();
      double c[3], norm = 0;
      do {
        norm = 0;
        for (double& e : c) {
          e = 2 * uniform() - 1;
          norm += e * e;
        }
      } while (norm < 1e-4 || norm > 1);
      norm = std::sqrt(norm);
      // Equal velocity scale per mode: |curl psi| ~ |k| |a|. A wave constant in
      // x and z has zero curl apart from the wall-normal part, kept as well.
      const double k = std::sqrt(M_.kx[m] * M_.kx[m] + M_.kz[m] * M_.kz[m] +
                                 (kPi / P_.h) * (kPi / P_.h));
      M_.ax[m] = c[0] / norm / k;
      M_.ay[m] = c[1] / norm / k;
      M_.az[m] = c[2] / norm / k;
    }
  }
  const char* name() const override { return "turbulent_channel"; }
  bool hasExactSolution() const override { return false; }
  bool isChannel() const override { return true; }

  // Mean profile plus the fluctuations as scaled by the last initialize() (the
  // mean alone before that).
  double velocity(int d, const double x[3], double /*t*/) const override {
    const double mean = d == 0 ? chanimpl::meanVelocity(P_, x[1]) : 0.0;
    return mean + scale_ * chanimpl::fluctuation(M_, P_, d, x[0], x[1], x[2]);
  }

  bool initialize(Field& u, Field& v, Field& w) const override {
    Field* vel[3] = {&u, &v, &w};
    double sum = 0;
    for (int d = 0; d < 3; ++d) sum += double(chanimpl::fluctuationSquareSum(*vel[d], d, M_, P_));
    const double rms = std::sqrt(sum / (3 * u.grid().volume()));
    scale_ = rms > 0 ? amplitude_ * P_.uTau / rms : 0.0;
    for (int d = 0; d < 3; ++d) chanimpl::setVelocity(*vel[d], d, M_, P_, scale_);
    return true;
  }

  double kineticEnergy(double) const override { return std::numeric_limits<double>::quiet_NaN(); }
  std::array<double, 3> bodyForce() const override { return {P_.uTau * P_.uTau / P_.h, 0, 0}; }

  std::string describe(const Grid& g) const override {
    const double wall = P_.uTau / P_.nu; // 1 / viscous length
    char s[512];
    std::snprintf(s, sizeof s,
                  "Re_tau %.1f (u_tau %g, h %g, forcing %g); resolution in wall units:\n"
                  "    dx+ %.2f  dz+ %.2f  dy+ %.3f (wall) .. %.2f (max);  Lx+ %.0f  Lz+ %.0f",
                  P_.uTau * P_.h / P_.nu, P_.uTau, P_.h, P_.uTau * P_.uTau / P_.h,
                  double(g.x().maxDx()) * wall, double(g.z().maxDx()) * wall,
                  double(g.y().minDx()) * wall, double(g.y().maxDx()) * wall,
                  g.x().length() * wall, g.z().length() * wall);
    return s;
  }

private:
  chanimpl::Params P_;
  chanimpl::Modes M_;
  double amplitude_;
  mutable double scale_ = 0;
};

// Lid-driven cavity: lid y = y1 moves with u = U.
class Cavity final : public FlowCase {
public:
  explicit Cavity(double U) : U_(U) {}
  const char* name() const override { return "cavity"; }
  bool hasExactSolution() const override { return false; }
  double velocity(int, const double*, double) const override { return 0; }
  double kineticEnergy(double) const override { return std::numeric_limits<double>::quiet_NaN(); }
  std::array<double, 3> wallVelocity(int d, Side s) const override {
    if (d == 1 && s == Side::Hi) return {U_, 0, 0};
    return {0, 0, 0};
  }

private:
  double U_;
};

} // namespace

std::unique_ptr<FlowCase> makeFlowCase(const Config& cfg, const Grid& grid, double nu) {
  const std::string name = cfg.getString("case");
  const double U = cfg.getDouble("u0", 1.0);

  if (name == "taylor_green_2d") {
    const std::string plane = cfg.getString("plane", "xy");
    int a, b;
    if (plane == "xy") a = 0, b = 1;
    else if (plane == "yz") a = 1, b = 2;
    else if (plane == "zx") a = 2, b = 0;
    else throw std::invalid_argument("plane = '" + plane + "': expected xy|yz|zx");
    requirePeriodic(grid, a, name);
    requirePeriodic(grid, b, name);
    const double c[3] = {cfg.getDouble("translate_x", 0), cfg.getDouble("translate_y", 0),
                         cfg.getDouble("translate_z", 0)};
    const int third = 3 - a - b;
    if (c[third] != 0) requirePeriodic(grid, third, name + " (translate)");
    return std::make_unique<TaylorGreen2D>(grid, nu, U, a, b, c);
  }
  if (name == "taylor_green_3d") {
    for (int d = 0; d < 3; ++d) requirePeriodic(grid, d, name);
    return std::make_unique<TaylorGreen3D>(grid, U);
  }
  if (name == "abc") {
    for (int d = 0; d < 3; ++d) requirePeriodic(grid, d, name);
    const double L = grid.x().length();
    if (std::abs(grid.y().length() - L) > 1e-12 * L || std::abs(grid.z().length() - L) > 1e-12 * L)
      throw std::invalid_argument("abc: needs a cubic box (lx = ly = lz)");
    return std::make_unique<Abc>(grid, nu, cfg.getDouble("abc_a", 1.0), cfg.getDouble("abc_b", 1.0),
                                 cfg.getDouble("abc_c", 1.0));
  }
  if (name == "poiseuille") {
    requirePeriodic(grid, 0, name);
    requireWall(grid, 1, name);
    requirePeriodic(grid, 2, name);
    if (!(nu > 0)) throw std::invalid_argument("poiseuille: needs nu > 0");
    return std::make_unique<Poiseuille>(grid, nu, U, cfg.getBool("from_rest", true));
  }
  if (name == "turbulent_channel") {
    requirePeriodic(grid, 0, name);
    requireWall(grid, 1, name);
    requirePeriodic(grid, 2, name);
    if (!(nu > 0)) throw std::invalid_argument("turbulent_channel: needs nu > 0");
    const double uTau = cfg.getDouble("u_tau", 1.0);
    const double amp = cfg.getDouble("perturbation", 1.0);
    const int modes = cfg.getInt("perturbation_modes", 24);
    const int seed = cfg.getInt("seed", 1);
    if (!(uTau > 0)) throw std::invalid_argument("turbulent_channel: u_tau must be > 0");
    if (!(amp >= 0)) throw std::invalid_argument("turbulent_channel: perturbation must be >= 0");
    if (modes < 1 || modes > chanimpl::kMaxModes)
      throw std::invalid_argument("turbulent_channel: perturbation_modes must be in [1, " +
                                  std::to_string(chanimpl::kMaxModes) + "]");
    return std::make_unique<TurbulentChannel>(grid, nu, uTau, amp, modes, std::uint32_t(seed));
  }
  if (name == "cavity") {
    requireWall(grid, 0, name);
    requireWall(grid, 1, name);
    return std::make_unique<Cavity>(U);
  }
  throw std::invalid_argument("case = '" + name +
                              "': expected taylor_green_2d|taylor_green_3d|abc|poiseuille|"
                              "turbulent_channel|cavity");
}

} // namespace dns
