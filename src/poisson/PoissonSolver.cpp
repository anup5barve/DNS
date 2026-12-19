#include "poisson/PoissonSolver.hpp"

#include "poisson/FftSolver.hpp"
#include "poisson/PcgSolver.hpp"

#include <stdexcept>

namespace dns {

std::unique_ptr<PoissonSolver> makePoissonSolver(PoissonType type, const Grid& grid,
                                                 const PoissonOptions& opt) {
  switch (type) {
  case PoissonType::PCG: return std::make_unique<PcgSolver>(grid, opt);
  case PoissonType::FFT: return std::make_unique<FftSolver>(grid, opt);
  case PoissonType::Auto:
    if (FftSolver::supports(grid)) return std::make_unique<FftSolver>(grid, opt);
    return std::make_unique<PcgSolver>(grid, opt);
  }
  throw std::invalid_argument("makePoissonSolver: unknown type");
}

PoissonType poissonTypeFromString(const std::string& name) {
  if (name == "pcg") return PoissonType::PCG;
  if (name == "fft") return PoissonType::FFT;
  if (name == "auto") return PoissonType::Auto;
  throw std::invalid_argument("unknown Poisson solver '" + name + "' (pcg|fft|auto)");
}

const char* toString(PoissonType t) {
  switch (t) {
  case PoissonType::PCG: return "pcg";
  case PoissonType::FFT: return "fft";
  case PoissonType::Auto: return "auto";
  }
  return "?";
}

bool isSingular(const FieldBC& bc) {
  for (int d = 0; d < 3; ++d)
    for (Side s : {Side::Lo, Side::Hi})
      if (bc(d, s).type == BCType::Dirichlet) return false;
  return true;
}

} // namespace dns
