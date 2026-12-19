#include "core/Memory.hpp"

#include "core/Backend.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

namespace dns {
namespace mem {

namespace {
std::atomic<std::size_t> g_inUse{0}, g_peak{0};

void track(std::size_t bytes) {
  const std::size_t now = g_inUse += bytes;
  std::size_t peak = g_peak.load();
  while (now > peak && !g_peak.compare_exchange_weak(peak, now)) {}
}
} // namespace

std::size_t bytesInUse() { return g_inUse.load(); }
std::size_t peakBytes() { return g_peak.load(); }

#if defined(DNS_BACKEND_CUDA)

namespace {
void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}
} // namespace

void* allocate(std::size_t bytes) {
  void* p = nullptr;
  check(cudaMallocManaged(&p, bytes), "cudaMallocManaged");
  // Zero on the device (places the pages there), then wait: callers may write
  // on the host right away. Allocations are rare, so the sync costs nothing.
  check(cudaMemset(p, 0, bytes), "cudaMemset");
  detail::deviceSynchronize();
  track(bytes);
  return p;
}

void release(void* p, std::size_t bytes) noexcept {
  if (!p) return;
  cudaFree(p); // waits for kernels still using it
  g_inUse -= bytes;
}

void copy(void* dst, const void* src, std::size_t bytes) {
  check(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault), "cudaMemcpy");
  detail::g_devicePending = true; // device-to-device copies may still be running
}

void advise(void* p, std::size_t bytes, MemHint hint) {
  if (hint != MemHint::ReadMostly) return;
  int dev = 0;
  check(cudaGetDevice(&dev), "cudaGetDevice");
  // Only a placement hint: ignore devices that do not support it.
#if CUDART_VERSION >= 13000
  cudaMemLocation loc{};
  loc.type = cudaMemLocationTypeDevice;
  loc.id = dev;
  if (cudaMemAdvise(p, bytes, cudaMemAdviseSetReadMostly, loc) != cudaSuccess) cudaGetLastError();
#else
  if (cudaMemAdvise(p, bytes, cudaMemAdviseSetReadMostly, dev) != cudaSuccess) cudaGetLastError();
#endif
}

#else

void* allocate(std::size_t bytes) {
  void* p = std::calloc(bytes, 1);
  if (!p) throw std::bad_alloc();
  track(bytes);
  return p;
}

void release(void* p, std::size_t bytes) noexcept {
  if (!p) return;
  std::free(p);
  g_inUse -= bytes;
}

void copy(void* dst, const void* src, std::size_t bytes) { std::memcpy(dst, src, bytes); }

void advise(void*, std::size_t, MemHint) {}

#endif

} // namespace mem
} // namespace dns
