#include "bc/BC.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace dns {

namespace {
std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  return s;
}
} // namespace

BCType bcTypeFromString(const std::string& name) {
  const std::string s = lower(name);
  if (s == "periodic") return BCType::Periodic;
  if (s == "dirichlet") return BCType::Dirichlet;
  if (s == "neumann") return BCType::Neumann;
  if (s == "noslip" || s == "no-slip" || s == "wall") return BCType::NoSlip;
  throw std::invalid_argument("unknown BC '" + name + "' (periodic|dirichlet|neumann|noslip)");
}

const char* toString(BCType t) {
  switch (t) {
  case BCType::Unset: return "unset";
  case BCType::Periodic: return "periodic";
  case BCType::Dirichlet: return "dirichlet";
  case BCType::Neumann: return "neumann";
  case BCType::NoSlip: return "noslip";
  }
  return "?";
}

} // namespace dns
