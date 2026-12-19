#include "fields/Field.hpp"

#include "bc/BoundaryConditions.hpp"

#include <utility>

namespace dns {

const char* toString(Loc l) {
  switch (l) {
  case Loc::Cell: return "cell";
  case Loc::FaceX: return "face-x";
  case Loc::FaceY: return "face-y";
  case Loc::FaceZ: return "face-z";
  }
  return "?";
}

Field::Field(const Grid& grid, std::string name, Loc loc)
    : grid_(&grid), name_(std::move(name)), loc_(loc), ng_(grid.ng()) {
  idx_t ext[3];
  for (int d = 0; d < 3; ++d) {
    n_[d] = grid.axis(d).n() + stag(d);
    ext[d] = n_[d] + 2 * ng_;
    if (grid.axis(d).periodic()) setBC(d, BC::periodic());
  }
  sj_ = ext[0];
  sk_ = ext[0] * ext[1];
  base_ = ng_ * (1 + sj_ + sk_);
  data_ = Array<real_t>(std::size_t(ext[0] * ext[1] * ext[2])); // zero-filled
}

Range3 Field::all() const {
  return {-ng_, n_[0] + ng_, -ng_, n_[1] + ng_, -ng_, n_[2] + ng_};
}

Range3 Field::active() const {
  int lo[3], hi[3];
  for (int d = 0; d < 3; ++d) {
    lo[d] = 0;
    hi[d] = n_[d];
    if (stag(d)) {
      if (grid_->axis(d).periodic()) hi[d] = n_[d] - 1; // face n duplicates face 0
      else { lo[d] = 1; hi[d] = n_[d] - 1; }            // boundary faces set by BCs
    }
  }
  return {lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]};
}

real_t Field::coord(int d, int c) const {
  return stag(d) ? grid_->axis(d).xf(c) : grid_->axis(d).xc(c);
}

void Field::fill(real_t v) {
  real_t* p = data_.data();
  parallel_for(size(), DNS_LAMBDA(idx_t m) { p[m] = v; });
}

void Field::copyToHost(real_t* dst) const {
  mem::copy(dst, data_.data(), data_.size() * sizeof(real_t));
  fence();
}

void Field::copyFromHost(const real_t* src) {
  mem::copy(data_.data(), src, data_.size() * sizeof(real_t));
  fence();
}

void Field::fillGhosts() { dns::fillGhosts(*this); }

void Field::fillGhosts(int layers) { dns::fillGhosts(*this, layers); }

} // namespace dns
