#pragma once
// Fast Fourier transforms.
//
// FftPlan       1-D complex FFT on the host, any length: mixed radix (4, 2, 3,
//               5, then any other prime factor with a generic O(p) butterfly).
//               Used by the CPU backends' RealFft2D and as a test reference.
// RealFft2D     batched 2-D real <-> complex transforms of arrays laid out
//               [batch][nB][nA] (nA fastest), the layout of cuFFT's D2Z/Z2D:
//                 forward: X[t][kb][ka] = sum_{b,a} x[t][b][a] e^{-2 pi i (ka a/nA + kb b/nB)},
//                          ka in [0, nA/2], kb in [0, nB)
//                 inverse: the unnormalised inverse (inverse(forward(x)) = nA nB x),
//                          X assumed Hermitian in (ka, kb) as forward produces it.
//               CUDA: cuFFT (rank 2, or rank 1 if nB == 1, none if both are 1);
//               otherwise FftPlan lines, OpenMP over lines. Arrays are
//               Array<> memory (core/Memory.hpp); on CUDA the transform is
//               queued on the default stream, ordered with the kernels.

#include "core/Memory.hpp"
#include "core/Types.hpp"

#include <complex>
#include <memory>
#include <vector>

namespace dns {

// Layout-compatible with std::complex<real_t> and cufft(Double)Complex.
struct Cplx {
  real_t re, im;
};

class FftPlan {
public:
  explicit FftPlan(int n);
  int size() const { return n_; }

  // In-place, unnormalised. `work` must hold n values.
  void forward(std::complex<double>* x, std::complex<double>* work) const;
  void inverse(std::complex<double>* x, std::complex<double>* work) const;

private:
  void run(std::complex<double>* x, std::complex<double>* work, bool inverse) const;
  void pass(std::complex<double>* out, const std::complex<double>* in, int stride, int f,
            bool inverse, std::complex<double>* scratch) const;

  int n_;
  std::vector<int> radix_;               // factors, in order
  std::vector<std::complex<double>> tw_; // e^{-2 pi i m / n}
};

class RealFft2D {
public:
  RealFft2D(int nA, int nB, int batch);
  ~RealFft2D();
  RealFft2D(const RealFft2D&) = delete;
  RealFft2D& operator=(const RealFft2D&) = delete;

  int nA() const { return nA_; }
  int nB() const { return nB_; }
  int batch() const { return batch_; }
  std::size_t realSize() const { return std::size_t(nA_) * nB_ * batch_; }
  std::size_t complexSize() const { return std::size_t(nA_ / 2 + 1) * nB_ * batch_; }

  void forward(const Array<real_t>& in, Array<Cplx>& out);
  void inverse(Array<Cplx>& in, Array<real_t>& out); // overwrites `in`

private:
  struct Impl;
  int nA_, nB_, batch_;
  std::unique_ptr<Impl> impl_;
};

} // namespace dns
