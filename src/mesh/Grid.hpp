#pragma once
// Orthogonal, independently stretched grid for the staggered (MAC) layout.
//
// Per direction (shown for x), with ng ghost layers:
//   faces  f in [-ng, n+ng]  : xf(f)                 u lives here
//   cells  c in [-ng, n+ng)  : xc(c) = (xf(c) + xf(c+1)) / 2   p, scalars here
//   dx(c)  = xf(c+1) - xf(c)   cell width (control volume of p)
//   dxf(f) = xc(f)   - xc(f-1) centre-to-centre distance (control volume of u)
//
// Ghost geometry: walls mirror the interior widths about the boundary,
// periodic directions repeat them from the opposite end.
//
// Kernels use GridView/AxisView (raw pointers, DNS_INLINE accessors). The
// arrays are written once on construction and are read-mostly managed memory
// on CUDA, so AxisView also works on the host.

#include "core/Backend.hpp"
#include "core/Memory.hpp"
#include "core/Types.hpp"
#include "mesh/Stretching.hpp"

#include <vector>

namespace dns {

constexpr int kDefaultGhost = 3; // enough for WENO5

struct AxisSpec {
  int n = 1;
  double x0 = 0.0, x1 = 1.0;
  Stretching stretch{};
  bool periodic = false;
};

// Non-owning view; pointers are pre-offset so index 0 is the first interior entry.
struct AxisView {
  const real_t* xf_;
  const real_t* xc_;
  const real_t* dx_;
  const real_t* dxf_;

  DNS_INLINE real_t xf(int f) const { return xf_[f]; }
  DNS_INLINE real_t xc(int c) const { return xc_[c]; }
  DNS_INLINE real_t dx(int c) const { return dx_[c]; }
  DNS_INLINE real_t dxf(int f) const { return dxf_[f]; }
};

class Axis {
public:
  Axis() = default;
  Axis(const AxisSpec& spec, int ng);

  int n() const { return spec_.n; }
  int ng() const { return ng_; }
  bool periodic() const { return spec_.periodic; }
  double x0() const { return spec_.x0; }
  double x1() const { return spec_.x1; }
  double length() const { return spec_.x1 - spec_.x0; }
  const AxisSpec& spec() const { return spec_; }

  // Host access. The fence only matters on GPUs without concurrent managed
  // access (host reads of managed memory while a kernel runs would fault).
  real_t xf(int f) const { fence(); return xf_[f + ng_]; }
  real_t xc(int c) const { fence(); return xc_[c + ng_]; }
  real_t dx(int c) const { fence(); return dx_[c + ng_]; }
  real_t dxf(int f) const { fence(); return dxf_[f + ng_]; }

  real_t minDx() const; // over interior cells
  real_t maxDx() const;

  AxisView view() const {
    return {xf_.data() + ng_, xc_.data() + ng_, dx_.data() + ng_, dxf_.data() + ng_};
  }

private:
  AxisSpec spec_{};
  int ng_ = 0;
  Array<real_t> xf_, xc_, dx_, dxf_;
};

struct GridSpec {
  AxisSpec x, y, z;
  int ng = kDefaultGhost;
};

struct GridView {
  AxisView x, y, z;
  DNS_INLINE AxisView axis(int d) const { return d == 0 ? x : d == 1 ? y : z; }
  DNS_INLINE real_t vol(int i, int j, int k) const { return x.dx(i) * y.dx(j) * z.dx(k); }
};

class Grid {
public:
  explicit Grid(const GridSpec& spec);

  const Axis& x() const { return ax_[0]; }
  const Axis& y() const { return ax_[1]; }
  const Axis& z() const { return ax_[2]; }
  const Axis& axis(int d) const { return ax_[d]; }

  int nx() const { return ax_[0].n(); }
  int ny() const { return ax_[1].n(); }
  int nz() const { return ax_[2].n(); }
  int ng() const { return ng_; }
  idx_t numCells() const { return idx_t(nx()) * ny() * nz(); }
  Range3 cells() const { return {0, nx(), 0, ny(), 0, nz()}; }
  double volume() const { return ax_[0].length() * ax_[1].length() * ax_[2].length(); }

  GridView view() const { return {ax_[0].view(), ax_[1].view(), ax_[2].view()}; }

private:
  Axis ax_[3];
  int ng_;
};

} // namespace dns
