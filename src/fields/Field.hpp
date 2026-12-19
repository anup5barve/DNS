#pragma once
// Scalar field on the staggered (MAC) grid, with ng ghost layers.
//
// Location and index ranges per direction d (n = grid cells along d):
//   cell-centred along d : points c in [0, n)    at xc(c)
//   staggered along d    : faces  f in [0, n]    at xf(f)   (FaceX for d = x, ...)
// so p/scalars are Cell, u is FaceX, v is FaceY, w is FaceZ. Every direction
// has ng ghost layers on each side of that range.
//
// Staggered + wall direction: faces 0 and n lie on the boundary and are set by
// fillGhosts(). Staggered + periodic direction: face n duplicates face 0 and is
// also set by fillGhosts(). active() is the range a time integrator updates;
// everything else in all() is filled from it by the BCs.
//
// Memory is one contiguous block, i fastest, in managed memory on CUDA
// (core/Memory.hpp). Kernels use FieldView; the host accessors operator()
// fence() first, so host loops may follow kernels directly.

#include "bc/BC.hpp"
#include "core/Backend.hpp"
#include "core/Memory.hpp"
#include "core/Types.hpp"
#include "mesh/Grid.hpp"

#include <string>

namespace dns {

enum class Loc { Cell, FaceX, FaceY, FaceZ };

const char* toString(Loc l);

// 1 if a field at `l` is staggered (lives on faces) along direction d.
inline int staggered(Loc l, int d) { return l == Loc(int(Loc::FaceX) + d) ? 1 : 0; }

// Non-owning view; p points at (0,0,0).
template <class T> struct FieldViewT {
  T* p;
  idx_t sj, sk; // strides of j and k

  DNS_INLINE idx_t offset(int i, int j, int k) const { return i + sj * j + sk * k; }
  DNS_INLINE idx_t stride(int d) const { return d == 0 ? 1 : d == 1 ? sj : sk; }
  DNS_INLINE T& operator()(int i, int j, int k) const { return p[offset(i, j, k)]; }
};
using FieldView = FieldViewT<real_t>;
using ConstFieldView = FieldViewT<const real_t>;

class Field {
public:
  // BCs start as Periodic on periodic axes and Unset elsewhere.
  Field(const Grid& grid, std::string name, Loc loc);

  const std::string& name() const { return name_; }
  Loc loc() const { return loc_; }
  const Grid& grid() const { return *grid_; }
  int ng() const { return ng_; }
  int stag(int d) const { return staggered(loc_, d); }

  // Number of non-ghost points along d: n_d + stag(d).
  int n(int d) const { return n_[d]; }
  idx_t size() const { return idx_t(data_.size()); } // ghosts included

  Range3 interior() const { return {0, n_[0], 0, n_[1], 0, n_[2]}; }
  Range3 all() const;
  Range3 active() const;

  // Coordinate of point index `c` along d (xf if staggered, else xc).
  real_t coord(int d, int c) const;

  // Host access (waits for outstanding kernels).
  real_t& operator()(int i, int j, int k) {
    fence();
    return data_[base_ + offset(i, j, k)];
  }
  real_t operator()(int i, int j, int k) const {
    fence();
    return data_[base_ + offset(i, j, k)];
  }

  // For kernels (no fence).
  FieldView view() { return {data_.data() + base_, sj_, sk_}; }
  ConstFieldView view() const { return {data_.data() + base_, sj_, sk_}; }

  void fill(real_t v); // ghosts included; a kernel

  // The whole block, ghosts included (size() values, i fastest), for raw I/O
  // (io/Restart.hpp). Managed memory on CUDA: fence() before host access.
  real_t* data() { return data_.data(); }
  const real_t* data() const { return data_.data(); }
  // Copies the whole block (size() values) to / from host memory, ordered
  // after earlier kernels. On CUDA this is a DMA copy that leaves the managed
  // pages on the device (host access through operator() would migrate them).
  void copyToHost(real_t* dst) const;
  void copyFromHost(const real_t* src);
  // Offset of point (0,0,0) in the block.
  idx_t base() const { return base_; }

  FieldBC& bc() { return bc_; }
  const FieldBC& bc() const { return bc_; }
  void setBC(int d, Side s, const BC& b) { bc_(d, s) = b; }
  void setBC(int d, const BC& b) { bc_(d, Side::Lo) = b; bc_(d, Side::Hi) = b; }

  void fillGhosts();           // see bc/BoundaryConditions.hpp
  void fillGhosts(int layers); // first `layers` ghost layers only

private:
  idx_t offset(int i, int j, int k) const { return i + sj_ * j + sk_ * k; }

  const Grid* grid_;
  std::string name_;
  Loc loc_;
  int ng_;
  int n_[3];
  idx_t sj_, sk_, base_;
  Array<real_t> data_;
  FieldBC bc_;
};

} // namespace dns
