#include "mesh/Grid.hpp"

#include <algorithm>
#include <stdexcept>

namespace dns {

namespace {
int mod(int a, int b) { return ((a % b) + b) % b; }
} // namespace

Axis::Axis(const AxisSpec& spec, int ng) : spec_(spec), ng_(ng) {
  if (ng < 0) throw std::invalid_argument("Axis: ng must be >= 0");
  const int n = spec.n;
  const std::vector<double> in = stretchedFaces(n, spec.x0, spec.x1, spec.stretch);

  // Width of any (possibly ghost) cell c from the interior widths. Walls reflect
  // with period 2n (so ng > n also works), periodic axes repeat with period n.
  auto width = [&](int c) {
    int m = spec.periodic ? mod(c, n) : mod(c, 2 * n);
    if (m >= n) m = 2 * n - 1 - m;
    return in[m + 1] - in[m];
  };

  // Faces over one extra layer so dxf is defined at the outermost stored faces.
  const int ne = ng + 1;
  std::vector<double> f(n + 1 + 2 * ne);
  auto F = [&](int i) -> double& { return f[i + ne]; };
  for (int i = 0; i <= n; ++i) F(i) = in[i];
  for (int i = -1; i >= -ne; --i) F(i) = F(i + 1) - width(i);
  for (int i = n + 1; i <= n + ne; ++i) F(i) = F(i - 1) + width(i - 1);
  auto xc = [&](int c) { return 0.5 * (F(c) + F(c + 1)); };

  xf_ = Array<real_t>(n + 1 + 2 * ng);
  dxf_ = Array<real_t>(n + 1 + 2 * ng);
  xc_ = Array<real_t>(n + 2 * ng);
  dx_ = Array<real_t>(n + 2 * ng);
  fence();
  for (int i = -ng; i <= n + ng; ++i) {
    xf_[i + ng] = real_t(F(i));
    dxf_[i + ng] = real_t(xc(i) - xc(i - 1));
  }
  for (int c = -ng; c < n + ng; ++c) {
    xc_[c + ng] = real_t(xc(c));
    dx_[c + ng] = real_t(F(c + 1) - F(c));
  }
  for (Array<real_t>* a : {&xf_, &dxf_, &xc_, &dx_}) a->advise(MemHint::ReadMostly);
}

real_t Axis::minDx() const {
  fence();
  return *std::min_element(dx_.begin() + ng_, dx_.end() - ng_);
}
real_t Axis::maxDx() const {
  fence();
  return *std::max_element(dx_.begin() + ng_, dx_.end() - ng_);
}

Grid::Grid(const GridSpec& spec)
    : ax_{Axis(spec.x, spec.ng), Axis(spec.y, spec.ng), Axis(spec.z, spec.ng)}, ng_(spec.ng) {}

} // namespace dns
