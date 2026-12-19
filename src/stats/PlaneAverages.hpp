#pragma once
// Statistics of flows homogeneous in x and z (channel): averages over x-z
// planes, accumulated over time samples, as profiles along y.
//
// Each sample adds the plane means (over the nx * nz interior points of each
// y-row; x and z must be uniform for these to be area means) of these raw
// moments, at the points where they are best defined on the MAC grid:
//
//   cell rows j = 0..ny-1 (y = yc(j)):  u, w, p, u^2, w^2, p^2, u^3, u^4 at
//     their own points (u: x faces, w: z faces); uv, uw, vw, vv from the
//     velocities interpolated to the cell centre (two-point means)
//   face rows j = 0..ny   (y = yf(j)):  v, v^2 at the y faces
//
// Means are over samples with equal weights (sample at a fixed step interval
// with a near-constant dt). write() turns the raw moments into means and
// central moments:
//   <u'v'> = <uv> - U Vc   (Vc = v interpolated to the centre: (V_j + V_j+1)/2)
// plus the wall shear from the mean profile (see wallShear()).
//
// Kernels: one thread per (i, j) sums along z, then one per (j, moment) sums
// along x; the host adds the profiles in double precision.

#include "fields/Field.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace dns {

class PlaneAverages {
public:
  // Moments per row; cell moments first (rows 0..ny-1, row ny unused), then
  // face moments (rows 0..ny).
  enum Moment { U, W, P, UU, WW, PP, UUU, UUUU, UV, UW, VW, VVC, V, VV, kCount };
  static const char* name(int m);

  explicit PlaneAverages(const Grid& grid);

  // Adds one sample at time t. Ghosts of u, v, w must be filled (v's wall faces).
  void sample(const Field& u, const Field& v, const Field& w, const Field& p, double t);

  void reset();
  long samples() const { return samples_; }
  double tFirst() const { return tFirst_; } // time of the first sample
  double tLast() const { return tLast_; }

  // Time mean of moment m at row j (NaN without samples).
  double mean(int m, int j) const;

  // Writes <prefix>_cells.csv (y, means and central moments at the cell rows)
  // and <prefix>_faces.csv (V, v'v' at the face rows). Header comment lines give
  // the sample count, time window, nu and the wall shear / Re_tau from U.
  void write(const std::string& prefix, double nu) const;

  // Restart I/O of the accumulated sums (io/Restart.hpp); load() throws
  // std::runtime_error if the stored layout does not match this grid.
  void save(std::FILE* f) const;
  void load(std::FILE* f);

private:
  const Grid* grid_;
  int nx_, ny_, nz_;
  Array<real_t> partial_; // [m][j][i], sums along z
  Array<real_t> profile_; // [m][j], plane means of one sample
  std::vector<double> sum_; // [m][j], sum over samples
  long samples_ = 0;
  double tFirst_ = 0, tLast_ = 0;
};

// Wall shear stress nu dU/dy at a wall from the two nearest cell values u0, u1
// at distances d0 < d1 from it (the wall value is 0): exact for a parabola.
double wallShear(double nu, double u0, double d0, double u1, double d1);

// Instantaneous channel diagnostics: bulk velocity (volume mean of u) and the
// plane-averaged wall shear on the lower (y0) and upper (y1) walls, both as
// positive numbers for flow in +x. u's ghosts need not be filled. Needs ny >= 2.
struct ChannelMonitor {
  double bulk = 0, tauLo = 0, tauHi = 0;
};
ChannelMonitor channelMonitor(const Field& u, real_t nu);

} // namespace dns
