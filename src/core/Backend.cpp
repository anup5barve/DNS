#include "core/Backend.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace dns {

#if defined(DNS_BACKEND_CUDA)

namespace detail {

namespace {

[[noreturn]] void fail(cudaError_t e, const char* what) {
  throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorName(e) +
                           " (" + cudaGetErrorString(e) +
                           "); kernels run asynchronously, so it may come from an earlier "
                           "launch: rerun with CUDA_LAUNCH_BLOCKING=1 to locate it");
}

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) fail(e, what);
}

} // namespace

void deviceSynchronize() {
  g_devicePending = false;
  check(cudaDeviceSynchronize(), "fence (cudaDeviceSynchronize)");
}

void checkLaunch(const char* what) { check(cudaGetLastError(), what); }

void* reductionScratch(std::size_t bytes) {
  static void* buf = nullptr; // never freed: the context may be gone at exit
  static std::size_t cap = 0;
  if (bytes > cap) {
    // cudaFree waits for kernels that may still read the old buffer.
    if (buf) check(cudaFree(buf), "reductionScratch (cudaFree)");
    check(cudaMalloc(&buf, bytes), "reductionScratch (cudaMalloc)");
    cap = bytes;
  }
  return buf;
}

void copyToHost(void* dst, const void* src, std::size_t bytes) {
  // The legacy default stream orders this after every kernel issued so far.
  check(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "parallel_reduce (result copy)");
  g_devicePending = false;
}

unsigned maxReduceBlocks() {
  static unsigned n = 0;
  if (!n) {
    int dev = 0, sms = 0, threads = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "SM count");
    check(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, dev),
          "threads per SM");
    n = unsigned(sms) * unsigned(std::max(threads / int(kBlock), 1));
  }
  return n;
}

void rangeTooLarge(idx_t n) {
  throw std::length_error("CUDA backend: range of " + std::to_string(n) +
                          " points exceeds the 32-bit kernel index (2^31 - 1)");
}

} // namespace detail

std::string backendDescription() {
  int dev = 0;
  cudaDeviceProp p{};
  if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
    cudaGetLastError();
    return "CUDA (no usable device)";
  }
  int rt = 0;
  cudaRuntimeGetVersion(&rt);
  char s[512];
  std::snprintf(s, sizeof s, "CUDA %d.%d on %s (cc %d.%d, %d SMs, %.1f GiB)", rt / 1000,
                (rt % 1000) / 10, p.name, p.major, p.minor, p.multiProcessorCount,
                double(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
  return s;
}

#else

std::string backendDescription() {
  const int n = numThreads();
  return std::string(backendName()) + " (" + std::to_string(n) + " thread" + (n == 1 ? "" : "s") +
         ")";
}

#endif

} // namespace dns
