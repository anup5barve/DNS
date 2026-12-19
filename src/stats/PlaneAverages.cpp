#include "stats/PlaneAverages.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace dns {

namespace pavgimpl {
// Named (not anonymous): encloses CUDA extended lambdas (core/Backend.hpp).

constexpr int kM = PlaneAverages::kCount;

// partial[m][j][i] = sum over k of moment m at row j, column i.
void columnSums(const Field& u, const Field& v, const Field& w, const Field& p, real_t* partial,
                int nx, int ny, int nz) {
  const ConstFieldView Uf = u.view(), Vf = v.view(), Wf = w.view(), Pf = p.view();
  const idx_t rows = ny + 1;
  parallel_for(Range3{0, nx, 0, ny + 1, 0, 1}, DNS_LAMBDA(int i, int j, int) {
    real_t s[kM];
    for (int m = 0; m < kM; ++m) s[m] = 0;
    for (int k = 0; k < nz; ++k) {
      if (j < ny) {
        const real_t u0 = Uf(i, j, k), u1 = Uf(i + 1, j, k);
        const real_t w0 = Wf(i, j, k), w1 = Wf(i, j, k + 1);
        const real_t v0 = Vf(i, j, k), v1 = Vf(i, j + 1, k);
        const real_t pc = Pf(i, j, k);
        const real_t uc = real_t(0.5) * (u0 + u1), vc = real_t(0.5) * (v0 + v1),
                     wc = real_t(0.5) * (w0 + w1);
        const real_t uu = u0 * u0;
        s[PlaneAverages::U] += u0;
        s[PlaneAverages::W] += w0;
        s[PlaneAverages::P] += pc;
        s[PlaneAverages::UU] += uu;
        s[PlaneAverages::WW] += w0 * w0;
        s[PlaneAverages::PP] += pc * pc;
        s[PlaneAverages::UUU] += uu * u0;
        s[PlaneAverages::UUUU] += uu * uu;
        s[PlaneAverages::UV] += uc * vc;
        s[PlaneAverages::UW] += uc * wc;
        s[PlaneAverages::VW] += vc * wc;
        s[PlaneAverages::VVC] += vc * vc;
      }
      const real_t vf = Vf(i, j, k);
      s[PlaneAverages::V] += vf;
      s[PlaneAverages::VV] += vf * vf;
    }
    for (int m = 0; m < kM; ++m) partial[(m * rows + j) * nx + i] = s[m];
  });
}

// profile[m][j] = (1 / (nx nz)) sum over i of partial[m][j][i].
void rowMeans(const real_t* partial, real_t* profile, int nx, int ny, int nz) {
  const idx_t rows = ny + 1;
  const real_t inv = real_t(1) / (real_t(nx) * real_t(nz));
  parallel_for(Range3{0, ny + 1, 0, kM, 0, 1}, DNS_LAMBDA(int j, int m, int) {
    const real_t* row = partial + (m * rows + j) * nx;
    real_t s = 0;
    for (int i = 0; i < nx; ++i) s += row[i];
    profile[m * rows + j] = s * inv;
  });
}

// Mean of u over the x-z plane at row j (uniform x and z).
real_t rowMean(const Field& u, int j) {
  const ConstFieldView Uf = u.view();
  const Grid& g = u.grid();
  const real_t s = parallel_sum(Range3{0, g.nx(), j, j + 1, 0, g.nz()},
                                DNS_LAMBDA(int i, int jj, int k) { return Uf(i, jj, k); });
  return s / (real_t(g.nx()) * real_t(g.nz()));
}

real_t bulk(const Field& u) {
  const ConstFieldView Uf = u.view();
  const GridView g = u.grid().view();
  const real_t s = parallel_sum(u.active(), DNS_LAMBDA(int i, int j, int k) {
    return g.x.dxf(i) * g.y.dx(j) * g.z.dx(k) * Uf(i, j, k);
  });
  return s / real_t(u.grid().volume());
}

} // namespace pavgimpl

const char* PlaneAverages::name(int m) {
  static const char* names[kCount] = {"U",  "W",  "P",  "uu", "ww", "pp", "uuu",
                                      "uuuu", "uv", "uw", "vw", "vvc", "V", "vv"};
  return m >= 0 && m < kCount ? names[m] : "?";
}

PlaneAverages::PlaneAverages(const Grid& grid)
    : grid_(&grid), nx_(grid.nx()), ny_(grid.ny()), nz_(grid.nz()),
      partial_(std::size_t(kCount) * (ny_ + 1) * nx_), profile_(std::size_t(kCount) * (ny_ + 1)),
      sum_(std::size_t(kCount) * (ny_ + 1), 0.0) {
  if (grid.y().periodic() || ny_ < 2)
    throw std::invalid_argument("PlaneAverages: needs y walls and ny >= 2");
}

void PlaneAverages::reset() {
  std::fill(sum_.begin(), sum_.end(), 0.0);
  samples_ = 0;
  tFirst_ = tLast_ = 0;
}

void PlaneAverages::sample(const Field& u, const Field& v, const Field& w, const Field& p,
                           double t) {
  for (const Field* f : {&u, &v, &w, &p})
    if (&f->grid() != grid_) throw std::invalid_argument("PlaneAverages: field on another grid");
  pavgimpl::columnSums(u, v, w, p, partial_.data(), nx_, ny_, nz_);
  pavgimpl::rowMeans(partial_.data(), profile_.data(), nx_, ny_, nz_);
  fence();
  for (std::size_t m = 0; m < sum_.size(); ++m) sum_[m] += double(profile_[m]);
  if (samples_ == 0) tFirst_ = t;
  tLast_ = t;
  ++samples_;
}

double PlaneAverages::mean(int m, int j) const {
  if (samples_ == 0) return std::numeric_limits<double>::quiet_NaN();
  return sum_[std::size_t(m) * (ny_ + 1) + j] / double(samples_);
}

double wallShear(double nu, double u0, double d0, double u1, double d1) {
  return nu * (u0 * d1 * d1 - u1 * d0 * d0) / (d0 * d1 * (d1 - d0));
}

void PlaneAverages::write(const std::string& prefix, double nu) const {
  const Axis& y = grid_->y();
  const double h = 0.5 * y.length();
  const auto open = [](const std::string& path) {
    const std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write '" + path + "'");
    return f;
  };
  const auto M = [&](int m, int j) { return mean(m, j); };

  const double tauLo = wallShear(nu, M(U, 0), y.xc(0) - y.x0(), M(U, 1), y.xc(1) - y.x0());
  const double tauHi = wallShear(nu, M(U, ny_ - 1), y.x1() - y.xc(ny_ - 1), M(U, ny_ - 2),
                                 y.x1() - y.xc(ny_ - 2));
  const double tau = 0.5 * (tauLo + tauHi);
  const double uTau = std::sqrt(std::abs(tau));
  char header[512];
  std::snprintf(header, sizeof header,
                "# samples = %ld\n# t_first = %.10g\n# t_last = %.10g\n# nu = %.10g\n# h = %.10g\n"
                "# tau_wall_lo = %.10g\n# tau_wall_hi = %.10g\n# u_tau = %.10g\n# re_tau = %.6g\n",
                samples_, tFirst_, tLast_, nu, h, tauLo, tauHi, uTau, uTau * h / nu);

  {
    std::FILE* f = open(prefix + "_cells.csv");
    std::fputs(header, f);
    std::fprintf(f, "j,y,U,W,P,uu,vv,ww,uv,uw,vw,pp,u_skew,u_flat\n");
    for (int j = 0; j < ny_; ++j) {
      const double Um = M(U, j), Wm = M(W, j), Pm = M(P, j);
      const double Vc = 0.5 * (M(V, j) + M(V, j + 1));
      const double uu = M(UU, j) - Um * Um;
      const double u3 = M(UUU, j) - 3 * Um * M(UU, j) + 2 * Um * Um * Um;
      const double u4 = M(UUUU, j) - 4 * Um * M(UUU, j) + 6 * Um * Um * M(UU, j) -
                        3 * Um * Um * Um * Um;
      std::fprintf(f, "%d,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.8e,%.8e\n",
                   j, double(y.xc(j)), Um, Wm, Pm, uu, M(VVC, j) - Vc * Vc, M(WW, j) - Wm * Wm,
                   M(UV, j) - Um * Vc, M(UW, j) - Um * Wm, M(VW, j) - Vc * Wm, M(PP, j) - Pm * Pm,
                   uu > 0 ? u3 / std::pow(uu, 1.5) : 0.0, uu > 0 ? u4 / (uu * uu) : 0.0);
    }
    std::fclose(f);
  }
  {
    std::FILE* f = open(prefix + "_faces.csv");
    std::fputs(header, f);
    std::fprintf(f, "j,y,V,vv\n");
    for (int j = 0; j <= ny_; ++j) {
      const double Vm = M(V, j);
      std::fprintf(f, "%d,%.12e,%.12e,%.12e\n", j, double(y.xf(j)), Vm, M(VV, j) - Vm * Vm);
    }
    std::fclose(f);
  }
}

namespace {
constexpr char kMagic[8] = {'P', 'A', 'V', 'G', '0', '0', '0', '1'};

void put(std::FILE* f, const void* p, std::size_t bytes) {
  if (bytes && std::fwrite(p, 1, bytes, f) != bytes)
    throw std::runtime_error("PlaneAverages: write failed");
}
void get(std::FILE* f, void* p, std::size_t bytes) {
  if (bytes && std::fread(p, 1, bytes, f) != bytes)
    throw std::runtime_error("PlaneAverages: truncated restart data");
}
} // namespace

void PlaneAverages::save(std::FILE* f) const {
  const std::int32_t dims[2] = {kCount, ny_};
  const std::int64_t n = samples_;
  put(f, kMagic, sizeof kMagic);
  put(f, dims, sizeof dims);
  put(f, &n, sizeof n);
  put(f, &tFirst_, sizeof tFirst_);
  put(f, &tLast_, sizeof tLast_);
  put(f, sum_.data(), sum_.size() * sizeof(double));
}

void PlaneAverages::load(std::FILE* f) {
  char magic[8];
  std::int32_t dims[2];
  std::int64_t n;
  get(f, magic, sizeof magic);
  if (std::memcmp(magic, kMagic, sizeof magic))
    throw std::runtime_error("PlaneAverages: bad restart data");
  get(f, dims, sizeof dims);
  if (dims[0] != kCount || dims[1] != ny_)
    throw std::runtime_error("PlaneAverages: restart data has another layout (ny " +
                             std::to_string(dims[1]) + ")");
  get(f, &n, sizeof n);
  get(f, &tFirst_, sizeof tFirst_);
  get(f, &tLast_, sizeof tLast_);
  get(f, sum_.data(), sum_.size() * sizeof(double));
  samples_ = long(n);
}

ChannelMonitor channelMonitor(const Field& u, real_t nu) {
  const Grid& g = u.grid();
  const Axis& y = g.y();
  const int ny = g.ny();
  if (y.periodic() || ny < 2) throw std::invalid_argument("channelMonitor: needs y walls, ny >= 2");
  ChannelMonitor c;
  c.bulk = double(pavgimpl::bulk(u));
  c.tauLo = wallShear(nu, pavgimpl::rowMean(u, 0), y.xc(0) - y.x0(), pavgimpl::rowMean(u, 1),
                      y.xc(1) - y.x0());
  c.tauHi = wallShear(nu, pavgimpl::rowMean(u, ny - 1), y.x1() - y.xc(ny - 1),
                      pavgimpl::rowMean(u, ny - 2), y.x1() - y.xc(ny - 2));
  return c;
}

} // namespace dns
