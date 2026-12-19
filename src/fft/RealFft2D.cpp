#include "core/Backend.hpp"
#include "fft/Fft.hpp"

#include <stdexcept>
#include <string>

#if defined(DNS_BACKEND_CUDA)
#include <cufft.h>
#endif

namespace dns {

namespace {
void checkSizes(const RealFft2D& f, std::size_t real, std::size_t cplx) {
  if (real != f.realSize() || cplx != f.complexSize())
    throw std::invalid_argument("RealFft2D: array sizes do not match the plan");
}
} // namespace

#if defined(DNS_BACKEND_CUDA)

#ifdef DNS_USE_FLOAT
constexpr cufftType kR2C = CUFFT_R2C, kC2R = CUFFT_C2R;
#else
constexpr cufftType kR2C = CUFFT_D2Z, kC2R = CUFFT_Z2D;
#endif

namespace {
void check(cufftResult r, const char* what) {
  if (r != CUFFT_SUCCESS)
    throw std::runtime_error(std::string("cuFFT error ") + std::to_string(int(r)) + " in " + what);
}
} // namespace

struct RealFft2D::Impl {
  int rank = 0; // 0: no transform (nA == nB == 1)
  cufftHandle fwd = 0, inv = 0;
  ~Impl() {
    if (rank) {
      cufftDestroy(fwd);
      cufftDestroy(inv);
    }
  }
};

RealFft2D::RealFft2D(int nA, int nB, int batch)
    : nA_(nA), nB_(nB), batch_(batch), impl_(std::make_unique<Impl>()) {
  if (nA < 1 || nB < 1 || batch < 1) throw std::invalid_argument("RealFft2D: sizes must be >= 1");
  if (nA == 1 && nB > 1) throw std::invalid_argument("RealFft2D: nA == 1 needs nB == 1");
  int n[2] = {nB, nA};
  if (nA > 1) {
    impl_->rank = nB > 1 ? 2 : 1;
    int* dims = nB > 1 ? n : n + 1;
    check(cufftPlanMany(&impl_->fwd, impl_->rank, dims, nullptr, 1, 0, nullptr, 1, 0, kR2C,
                        batch * (nB > 1 ? 1 : nB)),
          "cufftPlanMany (forward)");
    check(cufftPlanMany(&impl_->inv, impl_->rank, dims, nullptr, 1, 0, nullptr, 1, 0, kC2R,
                        batch * (nB > 1 ? 1 : nB)),
          "cufftPlanMany (inverse)");
  }
}

RealFft2D::~RealFft2D() = default;

void RealFft2D::forward(const Array<real_t>& in, Array<Cplx>& out) {
  checkSizes(*this, in.size(), out.size());
  if (!impl_->rank) { // 1 x 1: the transform is the identity
    const real_t* x = in.data();
    Cplx* y = out.data();
    parallel_for(idx_t(in.size()), DNS_LAMBDA(idx_t m) { y[m] = Cplx{x[m], 0}; });
    return;
  }
  // Out-of-place R2C leaves the input intact.
  auto* x = const_cast<real_t*>(in.data());
#ifdef DNS_USE_FLOAT
  check(cufftExecR2C(impl_->fwd, x, reinterpret_cast<cufftComplex*>(out.data())), "R2C");
#else
  check(cufftExecD2Z(impl_->fwd, x, reinterpret_cast<cufftDoubleComplex*>(out.data())), "D2Z");
#endif
  detail::g_devicePending = true;
}

void RealFft2D::inverse(Array<Cplx>& in, Array<real_t>& out) {
  checkSizes(*this, out.size(), in.size());
  if (!impl_->rank) {
    const Cplx* x = in.data();
    real_t* y = out.data();
    parallel_for(idx_t(out.size()), DNS_LAMBDA(idx_t m) { y[m] = x[m].re; });
    return;
  }
#ifdef DNS_USE_FLOAT
  check(cufftExecC2R(impl_->inv, reinterpret_cast<cufftComplex*>(in.data()), out.data()), "C2R");
#else
  check(cufftExecZ2D(impl_->inv, reinterpret_cast<cufftDoubleComplex*>(in.data()), out.data()),
        "Z2D");
#endif
  detail::g_devicePending = true;
}

#else // CPU: FftPlan lines

struct RealFft2D::Impl {
  FftPlan a, b;
  Impl(int nA, int nB) : a(nA), b(nB) {}
};

RealFft2D::RealFft2D(int nA, int nB, int batch) : nA_(nA), nB_(nB), batch_(batch) {
  if (nA < 1 || nB < 1 || batch < 1) throw std::invalid_argument("RealFft2D: sizes must be >= 1");
  if (nA == 1 && nB > 1) throw std::invalid_argument("RealFft2D: nA == 1 needs nB == 1");
  impl_ = std::make_unique<Impl>(nA, nB);
}

RealFft2D::~RealFft2D() = default;

void RealFft2D::forward(const Array<real_t>& in, Array<Cplx>& out) {
  checkSizes(*this, in.size(), out.size());
  const int nA = nA_, nB = nB_, nAh = nA / 2 + 1, lines = nB * batch_;
  const real_t* x = in.data();
  Cplx* y = out.data();
  const FftPlan &pa = impl_->a, &pb = impl_->b;
#if defined(DNS_BACKEND_OPENMP)
#pragma omp parallel
#endif
  {
    std::vector<std::complex<double>> line(std::max(nA, nB)), work(std::max(nA, nB));
    // Along A: real lines (t, b) -> first nA/2 + 1 coefficients.
#if defined(DNS_BACKEND_OPENMP)
#pragma omp for schedule(static)
#endif
    for (int l = 0; l < lines; ++l) {
      const real_t* xl = x + idx_t(l) * nA;
      for (int a = 0; a < nA; ++a) line[a] = xl[a];
      pa.forward(line.data(), work.data());
      Cplx* yl = y + idx_t(l) * nAh;
      for (int k = 0; k < nAh; ++k) yl[k] = Cplx{real_t(line[k].real()), real_t(line[k].imag())};
    }
    // Along B: complex columns (t, ka), stride nAh.
    if (nB > 1) {
#if defined(DNS_BACKEND_OPENMP)
#pragma omp for schedule(static)
#endif
      for (int c = 0; c < batch_ * nAh; ++c) {
        Cplx* col = y + idx_t(c / nAh) * nB * nAh + c % nAh;
        for (int b = 0; b < nB; ++b) line[b] = {double(col[idx_t(b) * nAh].re), double(col[idx_t(b) * nAh].im)};
        pb.forward(line.data(), work.data());
        for (int b = 0; b < nB; ++b) col[idx_t(b) * nAh] = Cplx{real_t(line[b].real()), real_t(line[b].imag())};
      }
    }
  }
}

void RealFft2D::inverse(Array<Cplx>& in, Array<real_t>& out) {
  checkSizes(*this, out.size(), in.size());
  const int nA = nA_, nB = nB_, nAh = nA / 2 + 1, lines = nB * batch_;
  Cplx* x = in.data();
  real_t* y = out.data();
  const FftPlan &pa = impl_->a, &pb = impl_->b;
#if defined(DNS_BACKEND_OPENMP)
#pragma omp parallel
#endif
  {
    std::vector<std::complex<double>> line(std::max(nA, nB)), work(std::max(nA, nB));
    if (nB > 1) {
#if defined(DNS_BACKEND_OPENMP)
#pragma omp for schedule(static)
#endif
      for (int c = 0; c < batch_ * nAh; ++c) {
        Cplx* col = x + idx_t(c / nAh) * nB * nAh + c % nAh;
        for (int b = 0; b < nB; ++b) line[b] = {double(col[idx_t(b) * nAh].re), double(col[idx_t(b) * nAh].im)};
        pb.inverse(line.data(), work.data());
        for (int b = 0; b < nB; ++b) col[idx_t(b) * nAh] = Cplx{real_t(line[b].real()), real_t(line[b].imag())};
      }
    }
    // Along A: Hermitian extension, inverse, real part (as C2R).
#if defined(DNS_BACKEND_OPENMP)
#pragma omp for schedule(static)
#endif
    for (int l = 0; l < lines; ++l) {
      const Cplx* xl = x + idx_t(l) * nAh;
      for (int k = 0; k < nAh; ++k) line[k] = {double(xl[k].re), double(xl[k].im)};
      for (int k = nAh; k < nA; ++k) line[k] = std::conj(line[nA - k]);
      pa.inverse(line.data(), work.data());
      real_t* yl = y + idx_t(l) * nA;
      for (int a = 0; a < nA; ++a) yl[a] = real_t(line[a].real());
    }
  }
}

#endif

} // namespace dns
