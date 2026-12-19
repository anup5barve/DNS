#pragma once
// Basic types and portability macros shared by every module.

#include <cstddef>

#if defined(__CUDACC__)
#define DNS_HOST_DEVICE __host__ __device__
#define DNS_LAMBDA [=] __host__ __device__
#else
#define DNS_HOST_DEVICE
#define DNS_LAMBDA [=]
#endif

#define DNS_INLINE DNS_HOST_DEVICE inline

namespace dns {

#ifdef DNS_USE_FLOAT
using real_t = float;
#else
using real_t = double;
#endif

// Linear (flattened) array index; i,j,k loop indices are plain int.
using idx_t = std::ptrdiff_t;

// Kernel-safe math helpers: std::abs / std::fmax are not device functions for
// every type and standard library. NaN propagates through absval.
DNS_INLINE real_t absval(real_t x) { return x < 0 ? -x : x; }
DNS_INLINE real_t maxval(real_t a, real_t b) { return a > b ? a : b; }
DNS_INLINE real_t minval(real_t a, real_t b) { return a < b ? a : b; }

} // namespace dns
