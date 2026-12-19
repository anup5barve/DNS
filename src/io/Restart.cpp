#include "io/Restart.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <system_error>

namespace dns {

namespace {

namespace fs = std::filesystem;

constexpr char kMagic[8] = {'D', 'N', 'S', 'R', 'S', 'T', '0', '1'};

struct File {
  std::FILE* f = nullptr;
  std::string path;
  ~File() {
    if (f) std::fclose(f);
  }
  void put(const void* p, std::size_t bytes) {
    if (bytes && std::fwrite(p, 1, bytes, f) != bytes)
      throw std::runtime_error("error writing '" + path + "' (disk full?)");
  }
  void get(void* p, std::size_t bytes) {
    if (bytes && std::fread(p, 1, bytes, f) != bytes)
      throw std::runtime_error("restart file '" + path + "' is truncated");
  }
  template <class T> void put(const T& v) { put(&v, sizeof v); }
  template <class T> T get() {
    T v;
    get(&v, sizeof v);
    return v;
  }
};

} // namespace

void writeRestart(const std::string& path, const Grid& grid, double t, std::int64_t steps,
                  const std::vector<const Field*>& fields, const PlaneAverages* avg) {
  const fs::path p(path);
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  const std::string tmp = path + ".tmp";
  {
    File out;
    out.path = tmp;
    out.f = std::fopen(tmp.c_str(), "wb");
    if (!out.f) throw std::runtime_error("cannot write '" + tmp + "'");
    out.put(kMagic, sizeof kMagic);
    const std::int32_t head[7] = {std::int32_t(sizeof(real_t)), grid.nx(), grid.ny(), grid.nz(),
                                  grid.ng(), std::int32_t(fields.size()), avg ? 1 : 0};
    out.put(head, sizeof head);
    out.put(t);
    out.put(steps);
    for (int d = 0; d < 3; ++d)
      for (int f = 0; f <= grid.axis(d).n(); ++f) out.put(double(grid.axis(d).xf(f)));

    std::vector<real_t> buf;
    for (const Field* fld : fields) {
      if (&fld->grid() != &grid) throw std::invalid_argument("writeRestart: field on another grid");
      const std::string& name = fld->name();
      out.put(std::int32_t(name.size()));
      out.put(name.data(), name.size());
      out.put(std::int32_t(fld->loc()));
      out.put(std::int64_t(fld->size()));
      buf.resize(std::size_t(fld->size()));
      fld->copyToHost(buf.data());
      out.put(buf.data(), buf.size() * sizeof(real_t));
    }
    if (avg) avg->save(out.f);
    if (std::fflush(out.f) != 0) throw std::runtime_error("error writing '" + tmp + "'");
    const int rc = std::fclose(out.f);
    out.f = nullptr;
    if (rc != 0) throw std::runtime_error("error closing '" + tmp + "'");
  }
  std::error_code ec;
  if (fs::exists(p)) fs::rename(p, path + ".prev", ec); // keep one older checkpoint
  fs::rename(tmp, p);
}

RestartInfo readRestart(const std::string& path, const Grid& grid,
                        const std::vector<Field*>& fields, PlaneAverages* avg) {
  File in;
  in.path = path;
  in.f = std::fopen(path.c_str(), "rb");
  if (!in.f) throw std::runtime_error("cannot read restart file '" + path + "'");
  char magic[8];
  in.get(magic, sizeof magic);
  if (std::memcmp(magic, kMagic, sizeof magic))
    throw std::runtime_error("'" + path + "' is not a DNS restart file");
  std::int32_t head[7];
  in.get(head, sizeof head);
  const auto fail = [&](const std::string& msg) {
    throw std::runtime_error("restart file '" + path + "': " + msg);
  };
  if (head[0] != std::int32_t(sizeof(real_t)))
    fail(std::string("written in ") + (head[0] == 8 ? "double" : "float") + " precision");
  if (head[1] != grid.nx() || head[2] != grid.ny() || head[3] != grid.nz())
    fail("grid is " + std::to_string(head[1]) + " x " + std::to_string(head[2]) + " x " +
         std::to_string(head[3]) + ", this run has " + std::to_string(grid.nx()) + " x " +
         std::to_string(grid.ny()) + " x " + std::to_string(grid.nz()));
  if (head[4] != grid.ng()) fail("different number of ghost layers");
  RestartInfo info;
  info.t = in.get<double>();
  info.steps = in.get<std::int64_t>();
  for (int d = 0; d < 3; ++d) {
    const Axis& a = grid.axis(d);
    const double tol = 1e-10 * a.length();
    for (int f = 0; f <= a.n(); ++f) {
      const double x = in.get<double>();
      if (!(std::abs(x - double(a.xf(f))) <= tol))
        fail(std::string("face coordinates along ") + "xyz"[d] +
             " differ (domain size or stretching changed)");
    }
  }

  const int nFields = head[5];
  std::vector<bool> loaded(fields.size(), false);
  std::vector<real_t> buf;
  for (int m = 0; m < nFields; ++m) {
    const std::int32_t len = in.get<std::int32_t>();
    if (len < 0 || len > 4096) fail("corrupt field header");
    std::string name(std::size_t(len), '\0');
    in.get(name.data(), name.size());
    const std::int32_t loc = in.get<std::int32_t>();
    const std::int64_t count = in.get<std::int64_t>();
    std::size_t idx = 0;
    while (idx < fields.size() && fields[idx]->name() != name) ++idx;
    if (idx == fields.size()) fail("unexpected field '" + name + "'");
    Field& fld = *fields[idx];
    if (loc != std::int32_t(fld.loc()) || count != std::int64_t(fld.size()))
      fail("field '" + name + "' has another location or size");
    buf.resize(std::size_t(count));
    in.get(buf.data(), buf.size() * sizeof(real_t));
    fld.copyFromHost(buf.data());
    loaded[idx] = true;
  }
  for (std::size_t m = 0; m < fields.size(); ++m)
    if (!loaded[m]) fail("field '" + fields[m]->name() + "' missing");

  info.hasAverages = head[6] != 0;
  if (info.hasAverages && avg) avg->load(in.f);
  return info;
}

} // namespace dns
