#include "Mms.hpp"
#include "operators/Operators.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dns;
using namespace dns::test;

namespace {

const Loc kLocs[] = {Loc::Cell, Loc::FaceX, Loc::FaceY, Loc::FaceZ};
const Mesh kMeshes[] = {Mesh::Uniform, Mesh::Stretched};

Loc faceLoc(int d) { return Loc(int(Loc::FaceX) + d); }

// All-periodic stretched grid, for conservation checks.
GridSpec periodicStretched() {
  GridSpec gs;
  gs.x = {20, 0.0, 2.0, {StretchType::Tanh, Cluster::Both, 2.0, 1.0}, true};
  gs.y = {14, -1.0, 1.0, {StretchType::Geometric, Cluster::Both, 2.0, 1.15}, true};
  gs.z = {9, 0.0, 1.5, {StretchType::Geometric, Cluster::Lower, 2.0, 1.1}, true};
  return gs;
}

// Sum of control volume * f (or |f|) over the active points.
double volumeIntegral(const Field& f, bool absolute = false) {
  const Grid& g = f.grid();
  const Range3 r = f.active();
  double s = 0;
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i) {
        const int p[3] = {i, j, k};
        double vol = 1;
        for (int d = 0; d < 3; ++d) vol *= f.stag(d) ? g.axis(d).dxf(p[d]) : g.axis(d).dx(p[d]);
        s += vol * (absolute ? std::abs(double(f(i, j, k))) : double(f(i, j, k)));
      }
  return s;
}

} // namespace

// ---- Order of accuracy ------------------------------------------------------------

TEST(Operators, GradientSecondOrder) {
  for (Mesh mesh : kMeshes)
    for (int d = 0; d < 3; ++d) {
      std::vector<Errors> err;
      for (int l = kFirstLevel; l < kLevels; ++l) {
        const Grid g(meshSpec(mesh, l));
        Field p(g, "p", Loc::Cell), out(g, "g", faceLoc(d));
        const Mms m = makeMms(g, Loc::Cell, d);
        setField(p, m);
        gradient(p, d, out);
        err.push_back(errors(out, [&](const double* x) { return m.d1(d, x); }));
      }
      expectOrder(convergence(std::string("grad ") + "xyz"[d] + " " + toString(mesh), err), 2);
    }
}

TEST(Operators, DivergenceSecondOrder) {
  for (Mesh mesh : kMeshes) {
    std::vector<Errors> err;
    for (int l = kFirstLevel; l < kLevels; ++l) {
      const Grid g(meshSpec(mesh, l));
      Field u(g, "u", Loc::FaceX), v(g, "v", Loc::FaceY), w(g, "w", Loc::FaceZ);
      Field out(g, "div", Loc::Cell);
      Mms m[3];
      Field* c[3] = {&u, &v, &w};
      for (int d = 0; d < 3; ++d) {
        m[d] = makeMms(g, faceLoc(d), d + 1);
        setField(*c[d], m[d]);
      }
      divergence(u, v, w, out);
      err.push_back(errors(out, [&](const double* x) {
        return m[0].d1(0, x) + m[1].d1(1, x) + m[2].d1(2, x);
      }));
    }
    expectOrder(convergence(std::string("div ") + toString(mesh), err), 2);
  }
}

TEST(Operators, LaplacianSecondOrderAllLocations) {
  for (Mesh mesh : kMeshes)
    for (Loc loc : kLocs)
      for (int seed : {0, 1}) { // both parities (Dirichlet / Neumann) on each wall
        std::vector<Errors> err;
        for (int l = kFirstLevel; l < kLevels; ++l) {
          const Grid g(meshSpec(mesh, l));
          Field phi(g, "phi", loc), out(g, "lap", loc);
          const Mms m = makeMms(g, loc, seed);
          setField(phi, m);
          laplacian(phi, out);
          err.push_back(errors(out, [&](const double* x) {
            return m.d2(0, x) + m.d2(1, x) + m.d2(2, x);
          }));
        }
        // Stretched: first order in the max norm at kinks of the width
        // distribution (walls, periodic seam, middle of geometric "both").
        expectOrder(convergence(std::string("lap ") + toString(loc) + " seed " +
                                    std::to_string(seed) + " " + toString(mesh),
                                err),
                    2, mesh == Mesh::Uniform ? 2 : 1);
      }
}

// ---- Discrete identities ----------------------------------------------------------

TEST(Operators, DivGradEqualsCellLaplacian) {
  // What the projection relies on: D(G p) with the wall-normal gradient set to
  // zero by the velocity BC equals the cell Laplacian with Neumann-0 p.
  for (Mesh mesh : kMeshes) {
    const Grid g(meshSpec(mesh, 0));
    Field p(g, "p", Loc::Cell);
    Mms m = makeMms(g, Loc::Cell, 0);
    for (int d = 0; d < 3; ++d) m.neumann[d] = !g.axis(d).periodic();
    for (auto& t : m.terms)
      for (int d = 0; d < 3; ++d)
        if (m.neumann[d]) t.ph[d] = kPi / 2;
    setField(p, m);

    Field gx(g, "gx", Loc::FaceX), gy(g, "gy", Loc::FaceY), gz(g, "gz", Loc::FaceZ);
    Field* G[3] = {&gx, &gy, &gz};
    for (int d = 0; d < 3; ++d) {
      for (int e = 0; e < 3; ++e)
        if (!g.axis(e).periodic()) G[d]->setBC(e, e == d ? BC::dirichlet(0) : BC::neumann(0));
      gradient(p, d, *G[d]);
      G[d]->fillGhosts();
    }
    Field dg(g, "dg", Loc::Cell), lap(g, "lap", Loc::Cell);
    divergence(gx, gy, gz, dg);
    laplacian(p, lap);

    double err = 0, scale = 0;
    const Range3 r = g.cells();
    for (int k = r.k0; k < r.k1; ++k)
      for (int j = r.j0; j < r.j1; ++j)
        for (int i = r.i0; i < r.i1; ++i) {
          err = std::max(err, std::abs(double(dg(i, j, k) - lap(i, j, k))));
          scale = std::max(scale, std::abs(double(lap(i, j, k))));
        }
    EXPECT_LT(err, 1e3 * std::numeric_limits<real_t>::epsilon() * scale) << toString(mesh);
  }
}

TEST(Operators, ConservativeOnPeriodicStretchedGrid) {
  const Grid g(periodicStretched());
  const double eps = std::numeric_limits<real_t>::epsilon();
  for (Loc loc : kLocs) {
    Field phi(g, "phi", loc), out(g, "lap", loc);
    setField(phi, makeMms(g, loc, 2));
    laplacian(phi, out);
    EXPECT_LT(std::abs(volumeIntegral(out)), 100 * eps * volumeIntegral(out, true)) << toString(loc);
  }
  Field u(g, "u", Loc::FaceX), v(g, "v", Loc::FaceY), w(g, "w", Loc::FaceZ), div(g, "d", Loc::Cell);
  setField(u, makeMms(g, Loc::FaceX, 1));
  setField(v, makeMms(g, Loc::FaceY, 2));
  setField(w, makeMms(g, Loc::FaceZ, 3));
  divergence(u, v, w, div);
  EXPECT_LT(std::abs(volumeIntegral(div)), 1e3 * eps * g.volume());
}

// ---- API ----------------------------------------------------------------------------

TEST(Operators, ScaleAddAndActiveRangeOnly) {
  const Grid g(meshSpec(Mesh::Stretched, 0));
  Field p(g, "p", Loc::Cell);
  setField(p, makeMms(g, Loc::Cell, 1));

  Field ref(g, "ref", Loc::FaceX), out(g, "out", Loc::FaceX);
  gradient(p, 0, ref);
  out.fill(2);
  gradient(p, 0, out, real_t(-0.5), Assign::Add);
  const Range3 a = out.active();
  double err = 0;
  for (int k = a.k0; k < a.k1; ++k)
    for (int j = a.j0; j < a.j1; ++j)
      for (int i = a.i0; i < a.i1; ++i)
        err = std::max(err, std::abs(double(out(i, j, k) - (2 - real_t(0.5) * ref(i, j, k)))));
  EXPECT_LT(err, 1e-5);
  // x is a wall axis: boundary faces 0 and n are left to the BCs.
  EXPECT_EQ(a.i0, 1);
  EXPECT_EQ(out(0, 0, 0), real_t(2));
  EXPECT_EQ(out(g.nx(), 0, 0), real_t(2));
  EXPECT_EQ(out(-1, 0, 0), real_t(2));
}

TEST(Operators, RejectsWrongLocations) {
  const Grid g(meshSpec(Mesh::Uniform, 0));
  Field c(g, "c", Loc::Cell), c2(g, "c2", Loc::Cell);
  Field u(g, "u", Loc::FaceX), v(g, "v", Loc::FaceY), w(g, "w", Loc::FaceZ);
  EXPECT_THROW(divergence(v, u, w, c), std::invalid_argument);
  EXPECT_THROW(divergence(u, v, w, u), std::invalid_argument);
  EXPECT_THROW(gradient(c, 1, u), std::invalid_argument);
  EXPECT_THROW(gradient(u, 0, u), std::invalid_argument);
  EXPECT_THROW(gradient(c, 3, u), std::invalid_argument);
  EXPECT_THROW(laplacian(c, u), std::invalid_argument);
  EXPECT_THROW(laplacian(c, c), std::invalid_argument);
  EXPECT_NO_THROW(laplacian(c, c2));

  const Grid other(meshSpec(Mesh::Uniform, 0));
  Field elsewhere(other, "e", Loc::Cell);
  EXPECT_THROW(laplacian(c, elsewhere), std::invalid_argument);
}
