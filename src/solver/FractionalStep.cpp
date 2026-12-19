#include "solver/FractionalStep.hpp"

#include "bc/BoundaryConditions.hpp"
#include "operators/Operators.hpp"
#include "operators/advection/Advection.hpp"
#include "stats/Statistics.hpp"

#include <cmath>
#include <stdexcept>

namespace dns {

FractionalStep::FractionalStep(FieldRegistry& fields, const FlowOptions& opt)
    : opt_(opt), vel_{&fields.get("u"), &fields.get("v"), &fields.get("w")},
      p_(fields.has("p") ? &fields.get("p") : &fields.add("p", Loc::Cell)),
      div_(fields.grid(), "fs_div", Loc::Cell),
      poisson_(makePoissonSolver(opt.poisson, fields.grid(), opt.poissonOptions)) {
  const Grid& grid = fields.grid();
  for (int d = 0; d < 3; ++d) detail::requireLoc(*vel_[d], Loc(int(Loc::FaceX) + d), grid,
                                                 "FractionalStep");
  detail::requireLoc(*p_, Loc::Cell, grid, "FractionalStep");
  for (int d = 0; d < 3; ++d) {
    validateBCs(*vel_[d]);
    if (grid.axis(d).periodic()) continue;
    for (Side s : {Side::Lo, Side::Hi})
      if (p_->bc()(d, s).type == BCType::Unset) p_->setBC(d, s, BC::neumann(0));
  }
  validateBCs(*p_);
}

void FractionalStep::addRhs(real_t /*t*/, const std::vector<Field*>& out, real_t scale) {
  if (out.size() != 3) throw std::invalid_argument("FractionalStep::addRhs: expected 3 fields");
  const Field &u = *vel_[0], &v = *vel_[1], &w = *vel_[2];
  for (int d = 0; d < 3; ++d) {
    Field& q = *out[d];
    advection(opt_.advection, u, v, w, *vel_[d], q, -scale, Assign::Add);
    if (opt_.nu != 0) laplacian(*vel_[d], q, opt_.nu * scale, Assign::Add);
    if (opt_.bodyForce[d] != 0) {
      const real_t f = scale * opt_.bodyForce[d];
      const FieldView Q = q.view();
      parallel_for(q.active(), DNS_LAMBDA(int i, int j, int k) { Q(i, j, k) += f; });
    }
  }
}

void FractionalStep::endStage(const RkStage& stage, const std::vector<Field*>& q) {
  fillGhosts();
  project(stage.b * stage.dt);
  // Keep q solenoidal: q_k = A q_{k-1} + dt (F_k - grad p_k).
  for (int d = 0; d < 3; ++d) gradient(*p_, d, *q[d], -stage.dt, Assign::Add);
}

ProjectionStats FractionalStep::project(real_t dtEff) {
  if (!(dtEff > 0)) throw std::invalid_argument("FractionalStep::project: dtEff must be > 0");
  divergence(*vel_[0], *vel_[1], *vel_[2], div_, 1 / dtEff);
  last_.divBefore = dtEff * rmsCells(div_);
  last_.poisson = poisson_->solve(*p_, div_);
  for (int d = 0; d < 3; ++d) gradient(*p_, d, *vel_[d], -dtEff, Assign::Add);
  fillGhosts();
  return last_;
}

real_t FractionalStep::divergenceNorm() {
  divergence(*vel_[0], *vel_[1], *vel_[2], div_);
  return rmsCells(div_);
}

void FractionalStep::fillGhosts() {
  for (Field* f : vel_) f->fillGhosts();
}

} // namespace dns
