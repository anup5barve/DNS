#pragma once
// Execution backend. Kernels are written once as lambdas taking (i,j,k) and
// dispatched here to CUDA, OpenMP or serial loops. i is the fastest index.
//
//   parallel_for(Range3{0,nx,0,ny,0,nz}, DNS_LAMBDA(int i, int j, int k) {...});
//   real_t s = parallel_sum(range, DNS_LAMBDA(int i, int j, int k) { return ...; });
//
// CUDA: one thread per point of the flattened range (256-thread blocks);
// parallel_for returns immediately, parallel_reduce waits for the result
// (block partials combined on the host in block order, so sums are
// reproducible on a given GPU). Host code that reads or writes memory a kernel
// may still be using must call fence() first; Field and Axis host accessors do.
// Data lives in managed memory (core/Memory.hpp).
//
// Kernel rules (CUDA extended lambdas, nvcc --extended-lambda):
//   - capture by value only, and never `this`: copy what the kernel needs
//     (views, scalars, small arrays) into locals first;
//   - the enclosing function must not be a private/protected member (gtest's
//     TEST bodies are private: call a free function or use a functor), must not
//     be a constructor, nor have a deduced return type;
//   - call only DNS_INLINE / DNS_HOST_DEVICE functions; for math use the
//     helpers in core/Types.hpp (std::abs etc. are host-only for some types).

#include "core/Types.hpp"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#if !defined(DNS_BACKEND_CUDA) && !defined(DNS_BACKEND_OPENMP) && !defined(DNS_BACKEND_SERIAL)
#define DNS_BACKEND_SERIAL
#endif

#if defined(DNS_BACKEND_CUDA) && !defined(__CUDACC__)
#error "CUDA backend: compile this file with nvcc (list it in dns_cuda_sources() in CMake)"
#endif

#if defined(DNS_BACKEND_OPENMP)
#include <omp.h>
#endif

namespace dns {

// Half-open index box [i0,i1) x [j0,j1) x [k0,k1). Bounds may be negative to
// include ghost cells.
struct Range3 {
  int i0, i1, j0, j1, k0, k1;

  DNS_INLINE bool empty() const { return i1 <= i0 || j1 <= j0 || k1 <= k0; }
  DNS_INLINE idx_t size() const {
    return empty() ? 0 : idx_t(i1 - i0) * idx_t(j1 - j0) * idx_t(k1 - k0);
  }
};

// OpenMP: ranges smaller than this run on the calling thread; forking a team
// costs more than the work (tens of us per region on small 2-D grids).
constexpr idx_t kOmpMinWork = 16384;

namespace op {
template <class T> struct Sum {
  static constexpr T identity() { return T(0); }
  DNS_INLINE T operator()(T a, T b) const { return a + b; }
};
template <class T> struct Max {
  static constexpr T identity() { return std::numeric_limits<T>::lowest(); }
  DNS_INLINE T operator()(T a, T b) const { return a > b ? a : b; }
};
template <class T> struct Min {
  static constexpr T identity() { return std::numeric_limits<T>::max(); }
  DNS_INLINE T operator()(T a, T b) const { return a < b ? a : b; }
};
} // namespace op

inline const char* backendName() {
#if defined(DNS_BACKEND_CUDA)
  return "CUDA";
#elif defined(DNS_BACKEND_OPENMP)
  return "OpenMP";
#else
  return "Serial";
#endif
}

inline int numThreads() {
#if defined(DNS_BACKEND_OPENMP)
  return omp_get_max_threads();
#else
  return 1;
#endif
}

// One line about where kernels run: GPU name, SMs, compute capability and
// memory for CUDA; the thread count otherwise.
std::string backendDescription();

namespace detail {
#if defined(DNS_BACKEND_CUDA)
inline bool g_devicePending = false; // kernels or copies issued since the last sync

void deviceSynchronize();           // waits, clears g_devicePending; throws on CUDA errors
void checkLaunch(const char* what); // throws if the launch failed
void* reductionScratch(std::size_t bytes);              // device buffer, reused
void copyToHost(void* dst, const void* src, std::size_t bytes); // waits for all work
unsigned maxReduceBlocks();
[[noreturn]] void rangeTooLarge(idx_t n);
#endif
} // namespace detail

// Waits for outstanding kernels before host code touches their data. No-op on
// the CPU backends.
inline void fence() {
#if defined(DNS_BACKEND_CUDA)
  if (detail::g_devicePending) detail::deviceSynchronize();
#endif
}

#if defined(DNS_BACKEND_CUDA)
namespace detail {

constexpr unsigned kBlock = 256;

// Flattened index m -> (i, j, k) of r, i fastest.
struct Flat {
  Range3 r;
  unsigned ni, nj;
  DNS_INLINE void point(unsigned m, int& i, int& j, int& k) const {
    const unsigned q = m / ni;
    i = r.i0 + int(m - q * ni);
    j = r.j0 + int(q % nj);
    k = r.k0 + int(q / nj);
  }
};

inline Flat flat(const Range3& r) {
  const idx_t n = r.size();
  if (n > idx_t(std::numeric_limits<int>::max())) rangeTooLarge(n);
  return {r, unsigned(r.i1 - r.i0), unsigned(r.j1 - r.j0)};
}

template <class F> __global__ void forKernel(Flat fl, unsigned n, F f) {
  const unsigned m = blockIdx.x * kBlock + threadIdx.x;
  if (m >= n) return;
  int i, j, k;
  fl.point(m, i, j, k);
  f(i, j, k);
}

template <class F> __global__ void forKernel1(unsigned n, F f) {
  const unsigned m = blockIdx.x * kBlock + threadIdx.x;
  if (m < n) f(idx_t(m));
}

// Grid-stride partial reduction: one partial per block.
template <class T, class Op, class F>
__global__ void reduceKernel(Flat fl, unsigned n, Op op, F f, T* partial) {
  __shared__ T s[kBlock];
  T local = Op::identity();
  for (unsigned m = blockIdx.x * kBlock + threadIdx.x; m < n; m += gridDim.x * kBlock) {
    int i, j, k;
    fl.point(m, i, j, k);
    local = op(local, f(i, j, k));
  }
  s[threadIdx.x] = local;
  __syncthreads();
  for (unsigned h = kBlock / 2; h > 0; h /= 2) {
    if (threadIdx.x < h) s[threadIdx.x] = op(s[threadIdx.x], s[threadIdx.x + h]);
    __syncthreads();
  }
  if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

inline unsigned blocksFor(idx_t n) { return unsigned((n + kBlock - 1) / kBlock); }

} // namespace detail
#endif

// ---- parallel_for -----------------------------------------------------------

template <class F>
inline void parallel_for(idx_t n, F f) {
#if defined(DNS_BACKEND_CUDA)
  if (n <= 0) return;
  if (n > idx_t(std::numeric_limits<int>::max())) detail::rangeTooLarge(n);
  detail::forKernel1<<<detail::blocksFor(n), detail::kBlock>>>(unsigned(n), f);
  detail::checkLaunch("parallel_for");
  detail::g_devicePending = true;
#else
#if defined(DNS_BACKEND_OPENMP)
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
#endif
  for (idx_t m = 0; m < n; ++m) f(m);
#endif
}

template <class F>
inline void parallel_for(const Range3& r, F f) {
#if defined(DNS_BACKEND_CUDA)
  if (r.empty()) return;
  const detail::Flat fl = detail::flat(r);
  const idx_t n = r.size();
  detail::forKernel<<<detail::blocksFor(n), detail::kBlock>>>(fl, unsigned(n), f);
  detail::checkLaunch("parallel_for");
  detail::g_devicePending = true;
#else
#if defined(DNS_BACKEND_OPENMP)
#pragma omp parallel for collapse(2) schedule(static) if (r.size() >= kOmpMinWork)
#endif
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) f(i, j, k);
#endif
}

// ---- parallel_reduce --------------------------------------------------------
// Deterministic for a fixed thread count (OpenMP: static partition, partials
// combined in thread order) or a fixed GPU (fixed block count, partials
// combined in block order). T = Op::identity()'s type must be trivially
// copyable (CUDA: it lives in shared memory).

template <class Op, class F>
inline auto parallel_reduce(const Range3& r, Op op, F f) {
  using T = decltype(Op::identity());
  if (r.empty()) return Op::identity();

#if defined(DNS_BACKEND_CUDA)
  const detail::Flat fl = detail::flat(r);
  const idx_t n = r.size();
  const unsigned blocks = std::min(detail::blocksFor(n), detail::maxReduceBlocks());
  T* partial = static_cast<T*>(detail::reductionScratch(blocks * sizeof(T)));
  detail::reduceKernel<T><<<blocks, detail::kBlock>>>(fl, unsigned(n), op, f, partial);
  detail::checkLaunch("parallel_reduce");
  std::vector<T> h(blocks);
  detail::copyToHost(h.data(), partial, blocks * sizeof(T));
  T result = Op::identity();
  for (const T& v : h) result = op(result, v);
  return result;
#elif defined(DNS_BACKEND_OPENMP)
  std::vector<T> partial(omp_get_max_threads(), Op::identity());
#pragma omp parallel if (r.size() >= kOmpMinWork)
  {
    T local = Op::identity();
#pragma omp for collapse(2) schedule(static)
    for (int k = r.k0; k < r.k1; ++k)
      for (int j = r.j0; j < r.j1; ++j)
        for (int i = r.i0; i < r.i1; ++i) local = op(local, f(i, j, k));
    partial[omp_get_thread_num()] = local;
  }
  T result = Op::identity();
  for (const T& v : partial) result = op(result, v);
  return result;
#else
  T result = Op::identity();
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) result = op(result, f(i, j, k));
  return result;
#endif
}

template <class F> inline real_t parallel_sum(const Range3& r, F f) {
  return parallel_reduce(r, op::Sum<real_t>{}, f);
}
template <class F> inline real_t parallel_max(const Range3& r, F f) {
  return parallel_reduce(r, op::Max<real_t>{}, f);
}
template <class F> inline real_t parallel_min(const Range3& r, F f) {
  return parallel_reduce(r, op::Min<real_t>{}, f);
}

} // namespace dns
