#include "mesh/Stretching.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>

namespace dns {

namespace {

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return char(std::tolower(c)); });
  return s;
}

// eta in [0,1] at s = i/n. Integer numerators keep Both exactly antisymmetric
// about s = 1/2.
double tanhEta(int i, int n, double beta, Cluster cl) {
  const double tb = std::tanh(beta);
  switch (cl) {
  case Cluster::Both: return 0.5 * (1.0 + std::tanh(beta * double(2 * i - n) / n) / tb);
  case Cluster::Lower: return 1.0 + std::tanh(beta * double(i - n) / n) / tb;
  case Cluster::Upper: return std::tanh(beta * double(i) / n) / tb;
  }
  return 0.0;
}

int geometricExponent(int c, int n, Cluster cl) {
  switch (cl) {
  case Cluster::Both: return std::min(c, n - 1 - c);
  case Cluster::Lower: return c;
  case Cluster::Upper: return n - 1 - c;
  }
  return 0;
}

} // namespace

std::vector<double> stretchedFaces(int n, double x0, double x1, const Stretching& s) {
  if (n < 1) throw std::invalid_argument("stretchedFaces: n must be >= 1");
  if (!std::isfinite(x0) || !std::isfinite(x1) || !(x1 > x0))
    throw std::invalid_argument("stretchedFaces: need finite x0 < x1");

  const double L = x1 - x0;
  std::vector<double> f(n + 1);

  switch (s.type) {
  case StretchType::Uniform:
    for (int i = 0; i <= n; ++i) f[i] = x0 + L * double(i) / n;
    break;

  case StretchType::Tanh:
    if (!(s.beta > 0.0) || !std::isfinite(s.beta))
      throw std::invalid_argument("stretchedFaces: tanh beta must be > 0");
    for (int i = 0; i <= n; ++i) f[i] = x0 + L * tanhEta(i, n, s.beta, s.cluster);
    break;

  case StretchType::Geometric: {
    if (!(s.ratio > 0.0) || !std::isfinite(s.ratio))
      throw std::invalid_argument("stretchedFaces: geometric ratio must be > 0");
    std::vector<double> sum(n + 1, 0.0);
    for (int c = 0; c < n; ++c)
      sum[c + 1] = sum[c] + std::pow(s.ratio, geometricExponent(c, n, s.cluster));
    for (int i = 0; i <= n; ++i) f[i] = x0 + L * (sum[i] / sum[n]);
    break;
  }
  }

  f[0] = x0;
  f[n] = x1;
  for (int i = 0; i < n; ++i)
    if (!(f[i + 1] > f[i]))
      throw std::invalid_argument("stretchedFaces: stretching too strong, faces collapse");
  return f;
}

StretchType stretchTypeFromString(const std::string& name) {
  const std::string s = lower(name);
  if (s == "uniform") return StretchType::Uniform;
  if (s == "tanh") return StretchType::Tanh;
  if (s == "geometric") return StretchType::Geometric;
  throw std::invalid_argument("unknown stretching '" + name + "' (uniform|tanh|geometric)");
}

Cluster clusterFromString(const std::string& name) {
  const std::string s = lower(name);
  if (s == "both") return Cluster::Both;
  if (s == "lower") return Cluster::Lower;
  if (s == "upper") return Cluster::Upper;
  throw std::invalid_argument("unknown cluster '" + name + "' (both|lower|upper)");
}

const char* toString(StretchType t) {
  switch (t) {
  case StretchType::Uniform: return "uniform";
  case StretchType::Tanh: return "tanh";
  case StretchType::Geometric: return "geometric";
  }
  return "?";
}

const char* toString(Cluster c) {
  switch (c) {
  case Cluster::Both: return "both";
  case Cluster::Lower: return "lower";
  case Cluster::Upper: return "upper";
  }
  return "?";
}

} // namespace dns
