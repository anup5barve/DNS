#include "fields/Field.hpp"
#include "fields/FieldRegistry.hpp"

#include <gtest/gtest.h>

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dns;

namespace {

GridSpec mixedSpec() {
  GridSpec gs;
  gs.x = {6, 0.0, 2.0, {}, true};
  gs.y = {5, -1.0, 1.0, {StretchType::Tanh, Cluster::Both, 2.0, 1.0}, false};
  gs.z = {4, 0.0, 1.0, {}, false};
  gs.ng = 2;
  return gs;
}

bool sameRange(const Range3& a, const Range3& b) {
  return a.i0 == b.i0 && a.i1 == b.i1 && a.j0 == b.j0 && a.j1 == b.j1 && a.k0 == b.k0 &&
         a.k1 == b.k1;
}

} // namespace

// Kernels in free functions (gtest TEST bodies cannot hold CUDA lambdas).
void writeIndexPattern(Field& f) {
  const FieldView v = f.view();
  parallel_for(f.all(), DNS_LAMBDA(int i, int j, int k) { v(i, j, k) = real_t(i + 100 * j + 10000 * k); });
}

real_t sumAll(const Field& f) {
  const ConstFieldView cv = f.view();
  return parallel_sum(f.all(), DNS_LAMBDA(int i, int j, int k) { return cv(i, j, k); });
}

TEST(Field, ExtentsPerLocation) {
  const Grid g(mixedSpec());
  const int ng = g.ng();
  for (Loc loc : {Loc::Cell, Loc::FaceX, Loc::FaceY, Loc::FaceZ}) {
    SCOPED_TRACE(toString(loc));
    const Field f(g, "f", loc);
    idx_t expect = 1;
    for (int d = 0; d < 3; ++d) {
      const int s = loc == Loc(int(Loc::FaceX) + d) ? 1 : 0;
      EXPECT_EQ(f.stag(d), s);
      EXPECT_EQ(f.n(d), g.axis(d).n() + s);
      expect *= f.n(d) + 2 * ng;
    }
    EXPECT_EQ(f.size(), expect);
    EXPECT_EQ(f.all().size(), f.size());
    EXPECT_TRUE(sameRange(f.interior(), Range3{0, f.n(0), 0, f.n(1), 0, f.n(2)}));
  }
}

TEST(Field, ActiveRange) {
  const Grid g(mixedSpec()); // x periodic, y and z walls
  EXPECT_TRUE(sameRange(Field(g, "p", Loc::Cell).active(), Range3{0, 6, 0, 5, 0, 4}));
  EXPECT_TRUE(sameRange(Field(g, "u", Loc::FaceX).active(), Range3{0, 6, 0, 5, 0, 4}));
  EXPECT_TRUE(sameRange(Field(g, "v", Loc::FaceY).active(), Range3{0, 6, 1, 5, 0, 4}));
  EXPECT_TRUE(sameRange(Field(g, "w", Loc::FaceZ).active(), Range3{0, 6, 0, 5, 1, 4}));
}

TEST(Field, IndexingIsContiguousAndViewMatchesHost) {
  const Grid g(mixedSpec());
  for (Loc loc : {Loc::Cell, Loc::FaceX, Loc::FaceY, Loc::FaceZ}) {
    SCOPED_TRACE(toString(loc));
    Field f(g, "f", loc);
    const FieldView v = f.view();
    const Range3 r = f.all();

    // Every stored point maps to a distinct offset in [base, base + size), i fastest.
    std::set<idx_t> offs;
    for (int k = r.k0; k < r.k1; ++k)
      for (int j = r.j0; j < r.j1; ++j)
        for (int i = r.i0; i < r.i1; ++i) {
          offs.insert(v.offset(i, j, k));
          if (i > r.i0) ASSERT_EQ(v.offset(i, j, k), v.offset(i - 1, j, k) + 1);
        }
    EXPECT_EQ(idx_t(offs.size()), f.size());
    EXPECT_EQ(*offs.rbegin() - *offs.begin() + 1, f.size());

    // Write through the view in a kernel, read back on the host.
    writeIndexPattern(f);
    for (int k = r.k0; k < r.k1; ++k)
      for (int j = r.j0; j < r.j1; ++j)
        for (int i = r.i0; i < r.i1; ++i) ASSERT_EQ(f(i, j, k), real_t(i + 100 * j + 10000 * k));

    f.fill(real_t(3));
    EXPECT_EQ(sumAll(f), real_t(3 * f.size()));
  }
}

TEST(Field, Coordinates) {
  const Grid g(mixedSpec());
  const Field p(g, "p", Loc::Cell), v(g, "v", Loc::FaceY);
  for (int j = -g.ng(); j < g.ny() + g.ng(); ++j) EXPECT_EQ(p.coord(1, j), g.y().xc(j));
  for (int j = -g.ng(); j <= g.ny() + g.ng(); ++j) EXPECT_EQ(v.coord(1, j), g.y().xf(j));
  EXPECT_EQ(v.coord(0, 2), g.x().xc(2));
}

TEST(Field, DefaultBCsFollowGridPeriodicity) {
  const Grid g(mixedSpec());
  const Field f(g, "f", Loc::Cell);
  for (Side s : {Side::Lo, Side::Hi}) {
    EXPECT_EQ(f.bc()(0, s).type, BCType::Periodic);
    EXPECT_EQ(f.bc()(1, s).type, BCType::Unset);
    EXPECT_EQ(f.bc()(2, s).type, BCType::Unset);
  }
}

// ---- FieldRegistry -------------------------------------------------------------

TEST(FieldRegistry, AddGetAndOrder) {
  const Grid g(mixedSpec());
  FieldRegistry reg(g);
  reg.addVelocity();
  Field& p = reg.add("p", Loc::Cell);
  Field& T = reg.add("T", Loc::Cell);

  EXPECT_EQ(reg.size(), 5);
  EXPECT_EQ(reg.names(), (std::vector<std::string>{"u", "v", "w", "p", "T"}));
  EXPECT_EQ(reg.get("u").loc(), Loc::FaceX);
  EXPECT_EQ(reg.get("v").loc(), Loc::FaceY);
  EXPECT_EQ(reg.get("w").loc(), Loc::FaceZ);
  EXPECT_TRUE(reg.has("T"));
  EXPECT_FALSE(reg.has("q"));
  EXPECT_EQ(&reg[3], &p);

  // References stay valid after more fields are added.
  for (int m = 0; m < 50; ++m) reg.add("s" + std::to_string(m), Loc::Cell);
  EXPECT_EQ(&reg.get("p"), &p);
  EXPECT_EQ(&reg.get("T"), &T);

  EXPECT_THROW(reg.add("p", Loc::Cell), std::invalid_argument);
  EXPECT_THROW(reg.get("q"), std::out_of_range);
  const FieldRegistry& creg = reg;
  EXPECT_EQ(&creg.get("T"), &T);
}
