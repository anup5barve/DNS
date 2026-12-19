// VTK output (.vtr read back byte by byte, .pvd) and centreline profiles.

#include "bc/BoundaryConditions.hpp"
#include "io/VtkWriter.hpp"
#include "stats/Statistics.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

using namespace dns;
namespace fs = std::filesystem;

namespace {

// Stretched in x (wall), uniform periodic y, geometric z (wall).
GridSpec testSpec() {
  GridSpec gs;
  gs.x = {5, 0.0, 2.0, {StretchType::Tanh, Cluster::Both, 1.5, 1.05}, false};
  gs.y = {4, -1.0, 1.0, {}, true};
  gs.z = {3, 0.5, 1.5, {StretchType::Geometric, Cluster::Lower, 2.0, 1.3}, false};
  return gs;
}

// Linear in every coordinate: face averages equal the values at the centres.
double linear(int c, double x, double y, double z) { return 1 + c + 2 * x - 3 * y + 0.5 * z; }

void setLinear(Field& f, int c) {
  const Range3 r = f.all();
  for (int k = r.k0; k < r.k1; ++k)
    for (int j = r.j0; j < r.j1; ++j)
      for (int i = r.i0; i < r.i1; ++i)
        f(i, j, k) = real_t(linear(c, f.coord(0, i), f.coord(1, j), f.coord(2, k)));
}

std::string readFile(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  std::ostringstream s;
  s << in.rdbuf();
  return s.str();
}

// Parsed .vtr: XML header and the appended arrays by name.
struct Vtr {
  std::string header;
  std::map<std::string, std::vector<real_t>> arrays;
  std::map<std::string, int> components;
};

Vtr parseVtr(const fs::path& p) {
  const std::string file = readFile(p);
  const std::string tag = "<AppendedData encoding=\"raw\">";
  const std::size_t at = file.find(tag);
  EXPECT_NE(at, std::string::npos);
  const std::size_t start = file.find('_', at + tag.size()) + 1;
  Vtr v;
  v.header = file.substr(0, at);
  const std::regex re("<DataArray type=\"(Float32|Float64)\" Name=\"([^\"]+)\"( NumberOfComponents=\"(\\d+)\")? "
                      "format=\"appended\" offset=\"(\\d+)\"/>");
  for (auto it = std::sregex_iterator(v.header.begin(), v.header.end(), re); it != std::sregex_iterator(); ++it) {
    const std::smatch& m = *it;
    EXPECT_EQ(m[1].str(), sizeof(real_t) == 8 ? "Float64" : "Float32");
    const std::size_t off = start + std::stoull(m[5].str());
    std::uint64_t bytes;
    std::memcpy(&bytes, file.data() + off, sizeof bytes);
    std::vector<real_t> data(bytes / sizeof(real_t));
    std::memcpy(data.data(), file.data() + off + sizeof bytes, bytes);
    v.arrays[m[2].str()] = data;
    v.components[m[2].str()] = m[4].matched ? std::stoi(m[4].str()) : 1;
  }
  return v;
}

fs::path tempDir(const char* name) {
  const fs::path d = fs::temp_directory_path() / name;
  fs::remove_all(d);
  return d;
}

} // namespace

TEST(Vtk, RectilinearGridRoundTrip) {
  const Grid g(testSpec());
  Field u(g, "u", Loc::FaceX), v(g, "v", Loc::FaceY), w(g, "w", Loc::FaceZ), p(g, "p", Loc::Cell);
  Field* f[4] = {&u, &v, &w, &p};
  for (int c = 0; c < 4; ++c) setLinear(*f[c], c);

  VtrWriter writer(g);
  writer.addVector("velocity", u, v, w);
  writer.addScalar("p", p);
  writer.addScalar("u_cell", u); // a face field as a scalar
  const fs::path dir = tempDir("dns_test_vtk");
  const fs::path file = dir / "sub" / "snap.vtr";
  writer.write(file.string(), 0.25);

  const Vtr vtr = parseVtr(file);
  EXPECT_NE(vtr.header.find("WholeExtent=\"0 5 0 4 0 3\""), std::string::npos);
  EXPECT_NE(vtr.header.find("Name=\"TimeValue\" NumberOfTuples=\"1\" format=\"ascii\">0.25<"),
            std::string::npos);
  EXPECT_NE(vtr.header.find("Scalars=\"p\" Vectors=\"velocity\""), std::string::npos);
  ASSERT_EQ(vtr.arrays.size(), 6u);

  for (int d = 0; d < 3; ++d) {
    const std::vector<real_t>& c = vtr.arrays.at(std::string(1, "xyz"[d]));
    ASSERT_EQ(int(c.size()), g.axis(d).n() + 1);
    for (int m = 0; m <= g.axis(d).n(); ++m) EXPECT_EQ(c[m], g.axis(d).xf(m));
  }

  const std::vector<real_t>&V = vtr.arrays.at("velocity"), &P = vtr.arrays.at("p"),
                           &Uc = vtr.arrays.at("u_cell");
  EXPECT_EQ(vtr.components.at("velocity"), 3);
  ASSERT_EQ(idx_t(V.size()), 3 * g.numCells());
  ASSERT_EQ(idx_t(P.size()), g.numCells());
  const double tol = sizeof(real_t) == 8 ? 1e-13 : 1e-5;
  double maxErr = 0;
  idx_t m = 0;
  for (int k = 0; k < g.nz(); ++k)
    for (int j = 0; j < g.ny(); ++j)
      for (int i = 0; i < g.nx(); ++i, ++m) { // VTK order: x fastest
        const double x = g.x().xc(i), y = g.y().xc(j), z = g.z().xc(k);
        EXPECT_EQ(P[m], p(i, j, k));
        for (int c = 0; c < 3; ++c)
          maxErr = std::max(maxErr, std::abs(V[3 * m + c] - linear(c, x, y, z)));
        maxErr = std::max(maxErr, std::abs(Uc[m] - linear(0, x, y, z)));
      }
  EXPECT_LT(maxErr, tol);
  std::printf("  vtr round trip: max cell-average error %.1e\n", maxErr);
  fs::remove_all(dir);
}

TEST(Vtk, PvdCollection) {
  const fs::path dir = tempDir("dns_test_pvd");
  PvdWriter pvd((dir / "run.pvd").string());
  pvd.add(0.0, (dir / "run_000000.vtr").string());
  pvd.add(1.5, (dir / "run_000010.vtr").string());
  const std::string s = readFile(dir / "run.pvd");
  EXPECT_NE(s.find("<VTKFile type=\"Collection\""), std::string::npos);
  EXPECT_NE(s.find("timestep=\"0\" part=\"0\" file=\"run_000000.vtr\""), std::string::npos);
  EXPECT_NE(s.find("timestep=\"1.5\" part=\"0\" file=\"run_000010.vtr\""), std::string::npos);
  fs::remove_all(dir);
}

TEST(LineProfile, NativePointsAndWallValues) {
  const Grid g(testSpec());
  Field u(g, "u", Loc::FaceX), p(g, "p", Loc::Cell);
  setLinear(u, 0);
  setLinear(p, 3);
  // Dirichlet data consistent with the linear field on the x walls.
  p.setBC(0, Side::Lo, BC::dirichlet(real_t(linear(3, 0.0, 0, 0))));
  p.setBC(0, Side::Hi, BC::dirichlet(real_t(linear(3, 2.0, 0, 0))));
  p.setBC(2, BC::neumann(0.5));
  p.fillGhosts();

  // Through a point between grid points across the line: linear interpolation is exact.
  const double pt[3] = {0.7, 0.13, 0.81};
  const double tol = sizeof(real_t) == 8 ? 1e-12 : 1e-5;

  // p along x (wall axis, cell-centred): walls + n centres.
  const LineProfile px = lineProfile(p, 0, pt);
  ASSERT_EQ(int(px.coord.size()), g.nx() + 2);
  EXPECT_EQ(px.coord.front(), 0.0);
  EXPECT_NEAR(px.coord.back(), 2.0, 1e-12);
  // Wall values are the (constant) Dirichlet data, interior points the field.
  EXPECT_NEAR(px.value.front(), linear(3, 0.0, 0, 0), tol);
  EXPECT_NEAR(px.value.back(), linear(3, 2.0, 0, 0), tol);
  for (std::size_t m = 1; m + 1 < px.coord.size(); ++m)
    EXPECT_NEAR(px.value[m], linear(3, px.coord[m], pt[1], pt[2]), tol) << m;

  // u along x (staggered, wall): faces 0..n. Along y (periodic, cell-centred): n centres.
  const LineProfile ux = lineProfile(u, 0, pt), uy = lineProfile(u, 1, pt);
  ASSERT_EQ(int(ux.coord.size()), g.nx() + 1);
  ASSERT_EQ(int(uy.coord.size()), g.ny());
  for (std::size_t m = 0; m < ux.coord.size(); ++m)
    EXPECT_NEAR(ux.value[m], linear(0, ux.coord[m], pt[1], pt[2]), tol);
  for (std::size_t m = 0; m < uy.coord.size(); ++m)
    EXPECT_NEAR(uy.value[m], linear(0, pt[0], uy.coord[m], pt[2]), tol);

  const double outside[3] = {5.0, 0, 1};
  EXPECT_THROW(lineProfile(p, 1, outside), std::invalid_argument);
}
