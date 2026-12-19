// Backend and memory: parallel_for / parallel_reduce on every backend, fence(),
// Array<T>. Kernels live in functors or free functions, not in TEST bodies:
// gtest's TestBody() is private, which CUDA extended lambdas do not allow.

#include "core/Backend.hpp"
#include "core/Memory.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <string>

using namespace dns;

// ---- kernels ------------------------------------------------------------------

void fillTwice(Array<real_t>& a) {
  real_t* p = a.data();
  parallel_for(idx_t(a.size()), DNS_LAMBDA(idx_t m) { p[m] = real_t(2 * m); });
}

// Counts visits of r's points in an array with g ghost layers around n.
void countVisits(Array<int>& count, const Range3& r, int g, int sx, int sy) {
  int* c = count.data();
  parallel_for(r, DNS_LAMBDA(int i, int j, int k) {
    c[(idx_t(k + g) * sy + (j + g)) * sx + (i + g)] += 1;
  });
}

void countCalls(const Range3& r, Array<int>& calls) {
  int* c = calls.data();
  parallel_for(r, DNS_LAMBDA(int, int, int) { c[0] += 1; });
}

struct IndexSum {
  DNS_INLINE real_t operator()(int i, int j, int k) const { return real_t(i + j + k); }
};
struct Paraboloid {
  DNS_INLINE real_t operator()(int i, int j, int k) const {
    return -real_t((i - 3) * (i - 3) + (j - 4) * (j - 4) + (k - 2) * (k - 2));
  }
};
struct One {
  DNS_INLINE real_t operator()(int, int, int) const { return real_t(1); }
};
struct Wavy {
  DNS_INLINE real_t operator()(int i, int j, int k) const {
    return real_t(std::sin(0.1 * i) * std::cos(0.2 * j) + 1e-3 * k);
  }
};

// Non-real reduction type, as PcgSolver uses.
struct Pair2 {
  real_t a, b;
};
struct SumPair2 {
  static constexpr Pair2 identity() { return {0, 0}; }
  DNS_INLINE Pair2 operator()(Pair2 x, Pair2 y) const { return {x.a + y.a, x.b + y.b}; }
};
struct CountAndSquares {
  DNS_INLINE Pair2 operator()(int i, int, int) const { return {real_t(1), real_t(i) * i}; }
};

// ---- tests ----------------------------------------------------------------------

TEST(Backend, NameIsKnown) {
  const std::string n = backendName();
  EXPECT_TRUE(n == "Serial" || n == "OpenMP" || n == "CUDA") << n;
  EXPECT_GE(numThreads(), 1);
  EXPECT_FALSE(backendDescription().empty());
}

TEST(Backend, Range3Size) {
  EXPECT_EQ((Range3{0, 4, 0, 3, 0, 2}).size(), 24);
  EXPECT_EQ((Range3{-1, 5, -1, 4, -1, 3}).size(), 6 * 5 * 4);
  EXPECT_TRUE((Range3{0, 0, 0, 3, 0, 2}).empty());
  EXPECT_EQ((Range3{2, 1, 0, 3, 0, 2}).size(), 0);
}

TEST(Backend, ParallelFor1D) {
  Array<real_t> a(1000);
  fillTwice(a);
  fence();
  for (std::size_t m = 0; m < a.size(); ++m) ASSERT_EQ(a[m], real_t(2 * m));
}

// Interior loop over an array with one ghost layer: every interior cell is
// visited exactly once and ghosts are untouched. Odd sizes exercise the
// flattened-index decomposition and partial blocks on the GPU.
TEST(Backend, ParallelFor3DVisitsInteriorOnce) {
  const int nx = 17, ny = 9, nz = 5, g = 1;
  const int sx = nx + 2 * g, sy = ny + 2 * g, sz = nz + 2 * g;
  Array<int> count(std::size_t(sx) * sy * sz);
  countVisits(count, Range3{0, nx, 0, ny, 0, nz}, g, sx, sy);
  fence();

  for (int k = -g; k < nz + g; ++k)
    for (int j = -g; j < ny + g; ++j)
      for (int i = -g; i < nx + g; ++i) {
        const bool interior = i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz;
        ASSERT_EQ(count[(idx_t(k + g) * sy + (j + g)) * sx + (i + g)], interior ? 1 : 0)
            << "at (" << i << "," << j << "," << k << ")";
      }
}

TEST(Backend, ParallelForEmptyRangeDoesNothing) {
  Array<int> calls(1);
  countCalls(Range3{0, 0, 0, 4, 0, 4}, calls);
  countCalls(Range3{3, 1, 0, 4, 0, 4}, calls);
  fence();
  EXPECT_EQ(calls[0], 0);
}

TEST(Backend, SumMatchesAnalytic) {
  const int nx = 32, ny = 20, nz = 12;
  const real_t s = parallel_sum(Range3{0, nx, 0, ny, 0, nz}, IndexSum{});
  // sum_i i = n(n-1)/2, multiplied by the extent of the other two directions
  const double exact = double(ny) * nz * nx * (nx - 1) / 2 + double(nx) * nz * ny * (ny - 1) / 2 +
                       double(nx) * ny * nz * (nz - 1) / 2;
  EXPECT_NEAR(s, exact, 1e-6 * exact);
}

// Large enough for many blocks and the grid-stride loop on a GPU.
TEST(Backend, LargeSumAndCustomReductionType) {
  const Range3 r{0, 301, 0, 157, 0, 61};
  const double n = double(r.size());
  EXPECT_EQ(parallel_sum(r, One{}), real_t(n)); // exact in double and in float (< 2^24)
  const Pair2 p = parallel_reduce(r, SumPair2{}, CountAndSquares{});
  EXPECT_EQ(p.a, real_t(n));
  const double sq = 157.0 * 61 * (300.0 * 301 * 601 / 6);
  EXPECT_NEAR(p.b, sq, (sizeof(real_t) == 8 ? 1e-12 : 1e-3) * sq); // float: 3e6-term round-off
}

TEST(Backend, MaxAndMinWithGhostOffsets) {
  const Range3 r{-1, 9, -1, 9, -1, 9};
  EXPECT_EQ(parallel_max(r, Paraboloid{}), real_t(0));
  // farthest corner from (3,4,2) is (-1|8, -1|8, 8) -> 25 + 25 + 36
  EXPECT_EQ(parallel_min(r, Paraboloid{}), real_t(-86));
}

TEST(Backend, EmptyReductionReturnsIdentity) {
  const Range3 r{0, 0, 0, 1, 0, 1};
  EXPECT_EQ(parallel_sum(r, One{}), real_t(0));
  EXPECT_EQ(parallel_max(r, One{}), std::numeric_limits<real_t>::lowest());
}

TEST(Backend, SumIsBitwiseReproducible) {
  const Range3 r{0, 64, 0, 48, 0, 32};
  const real_t a = parallel_sum(r, Wavy{});
  for (int rep = 0; rep < 5; ++rep) EXPECT_EQ(parallel_sum(r, Wavy{}), a);
}

TEST(Memory, ArrayIsZeroedAndCopiesDeeply) {
  Array<real_t> a(500);
  fence();
  for (std::size_t m = 0; m < a.size(); ++m) ASSERT_EQ(a[m], real_t(0));
  fillTwice(a);
  Array<real_t> b(a); // copy is ordered after the kernel
  fence();
  for (std::size_t m = 0; m < b.size(); ++m) ASSERT_EQ(b[m], real_t(2 * m));
  b[7] = -1;
  EXPECT_EQ(a[7], real_t(14));

  Array<real_t> c(500);
  c = b; // same size: reuses the buffer
  fence();
  EXPECT_EQ(c[7], real_t(-1));
  Array<real_t> d(3);
  d = a; // resize
  fence();
  EXPECT_EQ(d.size(), a.size());
  EXPECT_EQ(d[499], real_t(998));

  Array<real_t> e(std::move(d));
  EXPECT_EQ(e.size(), std::size_t(500));
  EXPECT_TRUE(d.empty());
}
