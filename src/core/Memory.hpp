#pragma once
// Owning arrays in memory that both the host and kernels can address.
//
//   CUDA          : managed (unified) memory; pages migrate on demand, so host
//                   code (initial conditions, I/O, error norms) and kernels use
//                   the same pointer. Kernels run asynchronously: host code must
//                   call fence() (core/Backend.hpp) before touching data a kernel
//                   may still be writing. Field and Axis host accessors do that.
//   OpenMP/Serial : ordinary host memory.
//
// Array<T> is a minimal vector for trivially copyable T: deep copy, move, no
// resize. New arrays are zero-filled (on the device for CUDA, asynchronously).
// MemHint::ReadMostly (CUDA) lets host and device keep read-only copies of the
// pages, for data written once on the host and then only read (grid geometry).

#include "core/Types.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>

namespace dns {

enum class MemHint { None, ReadMostly };

namespace mem {
void* allocate(std::size_t bytes);  // zero-filled; throws std::bad_alloc / std::runtime_error
void release(void* p, std::size_t bytes) noexcept; // bytes: as allocated
// Bytes currently allocated through allocate(), and the peak since start-up
// (library workspaces such as cuFFT's are not included).
std::size_t bytesInUse();
std::size_t peakBytes();
void copy(void* dst, const void* src, std::size_t bytes); // ordered after earlier kernels
void advise(void* p, std::size_t bytes, MemHint hint);   // no-op except on CUDA
} // namespace mem

template <class T> class Array {
  static_assert(std::is_trivially_copyable<T>::value, "Array<T> needs a trivially copyable T");

public:
  Array() = default;
  explicit Array(std::size_t n) : n_(n) {
    if (n_) p_ = static_cast<T*>(mem::allocate(n_ * sizeof(T)));
  }
  Array(const Array& o) : Array(o.n_) {
    if (n_) mem::copy(p_, o.p_, n_ * sizeof(T));
    advise(o.hint_);
  }
  Array(Array&& o) noexcept { swap(o); }
  Array& operator=(const Array& o) { // deep copy; reuses the buffer if sizes match
    if (this == &o) return *this;
    if (n_ != o.n_) {
      Array t(o);
      swap(t);
      return *this;
    }
    if (n_) mem::copy(p_, o.p_, n_ * sizeof(T));
    if (hint_ != o.hint_) advise(o.hint_);
    return *this;
  }
  Array& operator=(Array&& o) noexcept {
    swap(o);
    return *this;
  }
  ~Array() { mem::release(p_, n_ * sizeof(T)); }

  void swap(Array& o) noexcept {
    std::swap(p_, o.p_);
    std::swap(n_, o.n_);
    std::swap(hint_, o.hint_);
  }

  // Applies a placement hint (kept by copies). Call after the host has written
  // the contents.
  void advise(MemHint h) {
    hint_ = h;
    if (n_) mem::advise(p_, n_ * sizeof(T), h);
  }

  std::size_t size() const { return n_; }
  bool empty() const { return n_ == 0; }
  T* data() { return p_; }
  const T* data() const { return p_; }

  // Host element access: no fence; callers that follow kernels fence first.
  T& operator[](std::size_t m) { return p_[m]; }
  const T& operator[](std::size_t m) const { return p_[m]; }
  T* begin() { return p_; }
  T* end() { return p_ + n_; }
  const T* begin() const { return p_; }
  const T* end() const { return p_ + n_; }

private:
  T* p_ = nullptr;
  std::size_t n_ = 0;
  MemHint hint_ = MemHint::None;
};

} // namespace dns
