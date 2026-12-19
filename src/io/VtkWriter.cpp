#include "io/VtkWriter.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace dns {

namespace {

namespace fs = std::filesystem;

const char* vtkRealType() { return sizeof(real_t) == 8 ? "Float64" : "Float32"; }

bool littleEndian() {
  const std::uint16_t one = 1;
  unsigned char b;
  std::memcpy(&b, &one, 1);
  return b == 1;
}

std::FILE* openForWrite(const std::string& path, const char* mode) {
  const fs::path p(path);
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  std::FILE* f = std::fopen(path.c_str(), mode);
  if (!f) throw std::runtime_error("cannot write '" + path + "'");
  return f;
}

struct Closer {
  std::FILE* f;
  ~Closer() {
    if (f) std::fclose(f);
  }
};

std::string xmlEscape(const std::string& s) {
  std::string r;
  for (char c : s) {
    switch (c) {
    case '&': r += "&amp;"; break;
    case '<': r += "&lt;"; break;
    case '>': r += "&gt;"; break;
    case '"': r += "&quot;"; break;
    default: r += c;
    }
  }
  return r;
}

} // namespace

void VtrWriter::addScalar(const std::string& name, const Field& f) {
  if (&f.grid() != grid_) throw std::invalid_argument("VtrWriter: '" + f.name() + "' is on another grid");
  arrays_.push_back({name, {&f}});
}

void VtrWriter::addVector(const std::string& name, const Field& x, const Field& y, const Field& z) {
  for (const Field* f : {&x, &y, &z})
    if (&f->grid() != grid_)
      throw std::invalid_argument("VtrWriter: '" + f->name() + "' is on another grid");
  arrays_.push_back({name, {&x, &y, &z}});
}

void VtrWriter::write(const std::string& path, double time) const {
  const Grid& g = *grid_;
  const int n[3] = {g.nx(), g.ny(), g.nz()};
  const idx_t nCells = g.numCells();

  // Payload blocks in file order: coordinates x, y, z, then the arrays.
  std::vector<std::vector<real_t>> blocks;
  for (int d = 0; d < 3; ++d) {
    std::vector<real_t> c(n[d] + 1);
    for (int f = 0; f <= n[d]; ++f) c[f] = g.axis(d).xf(f);
    blocks.push_back(std::move(c));
  }
  // Each component is copied to the host in one block (no page migration of
  // GPU-resident managed memory), then averaged to the cell centres.
  std::vector<real_t> raw;
  for (const Array& a : arrays_) {
    const int nc = int(a.comps.size());
    std::vector<real_t> v(nCells * nc);
    for (int c = 0; c < nc; ++c) {
      const Field& fld = *a.comps[c];
      raw.resize(std::size_t(fld.size()));
      fld.copyToHost(raw.data());
      const ConstFieldView V = fld.view();
      const idx_t base = fld.base();
      const idx_t step = fld.stag(0) + fld.stag(1) * V.sj + fld.stag(2) * V.sk; // next face
      idx_t m = c;
      for (int k = 0; k < n[2]; ++k)
        for (int j = 0; j < n[1]; ++j)
          for (int i = 0; i < n[0]; ++i, m += nc) {
            const idx_t o = base + V.offset(i, j, k);
            v[m] = step ? real_t(0.5) * (raw[o] + raw[o + step]) : raw[o];
          }
    }
    blocks.push_back(std::move(v));
  }
  std::vector<std::uint64_t> offset(blocks.size());
  std::uint64_t off = 0;
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    offset[b] = off;
    off += sizeof(std::uint64_t) + blocks[b].size() * sizeof(real_t);
  }

  std::FILE* f = openForWrite(path, "wb");
  Closer closer{f};
  const char* T = vtkRealType();
  char ext[96];
  std::snprintf(ext, sizeof ext, "0 %d 0 %d 0 %d", n[0], n[1], n[2]);

  std::fprintf(f, "<?xml version=\"1.0\"?>\n");
  std::fprintf(f,
               "<VTKFile type=\"RectilinearGrid\" version=\"1.0\" byte_order=\"%s\" "
               "header_type=\"UInt64\">\n",
               littleEndian() ? "LittleEndian" : "BigEndian");
  std::fprintf(f, "  <RectilinearGrid WholeExtent=\"%s\">\n", ext);
  std::fprintf(f, "    <FieldData>\n");
  std::fprintf(f,
               "      <DataArray type=\"Float64\" Name=\"TimeValue\" NumberOfTuples=\"1\" "
               "format=\"ascii\">%.17g</DataArray>\n",
               time);
  std::fprintf(f, "    </FieldData>\n");
  std::fprintf(f, "    <Piece Extent=\"%s\">\n", ext);
  std::string scal, vec;
  for (const Array& a : arrays_) {
    std::string& s = a.comps.size() == 1 ? scal : vec;
    if (s.empty()) s = xmlEscape(a.name);
  }
  std::fprintf(f, "      <CellData");
  if (!scal.empty()) std::fprintf(f, " Scalars=\"%s\"", scal.c_str());
  if (!vec.empty()) std::fprintf(f, " Vectors=\"%s\"", vec.c_str());
  std::fprintf(f, ">\n");
  for (std::size_t a = 0; a < arrays_.size(); ++a)
    std::fprintf(f,
                 "        <DataArray type=\"%s\" Name=\"%s\" NumberOfComponents=\"%d\" "
                 "format=\"appended\" offset=\"%llu\"/>\n",
                 T, xmlEscape(arrays_[a].name).c_str(), int(arrays_[a].comps.size()),
                 (unsigned long long)offset[3 + a]);
  std::fprintf(f, "      </CellData>\n");
  std::fprintf(f, "      <Coordinates>\n");
  for (int d = 0; d < 3; ++d)
    std::fprintf(f,
                 "        <DataArray type=\"%s\" Name=\"%c\" format=\"appended\" "
                 "offset=\"%llu\"/>\n",
                 T, "xyz"[d], (unsigned long long)offset[d]);
  std::fprintf(f, "      </Coordinates>\n");
  std::fprintf(f, "    </Piece>\n");
  std::fprintf(f, "  </RectilinearGrid>\n");
  std::fprintf(f, "  <AppendedData encoding=\"raw\">\n   _");
  for (const std::vector<real_t>& b : blocks) {
    const std::uint64_t bytes = b.size() * sizeof(real_t);
    std::fwrite(&bytes, sizeof bytes, 1, f);
    if (bytes) std::fwrite(b.data(), 1, bytes, f);
  }
  std::fprintf(f, "\n  </AppendedData>\n</VTKFile>\n");
  if (std::ferror(f)) throw std::runtime_error("error writing '" + path + "'");
}

void PvdWriter::resume(double tMax) {
  entries_.clear();
  std::FILE* f = std::fopen(path_.c_str(), "r");
  if (!f) return;
  Closer closer{f};
  std::string text;
  char buf[4096];
  for (std::size_t r; (r = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, r);
  // Entries as written by add(): <DataSet timestep="T" part="0" file="F"/>
  const auto attr = [&](std::size_t from, std::size_t to, const char* key, std::string& out) {
    const std::string k = std::string(key) + "=\"";
    const std::size_t a = text.find(k, from);
    if (a == std::string::npos || a > to) return false;
    const std::size_t b = text.find('"', a + k.size());
    if (b == std::string::npos || b > to) return false;
    out = text.substr(a + k.size(), b - a - k.size());
    return true;
  };
  for (std::size_t pos = 0; (pos = text.find("<DataSet", pos)) != std::string::npos;) {
    const std::size_t end = text.find("/>", pos);
    if (end == std::string::npos) break;
    std::string ts, file;
    if (attr(pos, end, "timestep", ts) && attr(pos, end, "file", file)) {
      const double t = std::strtod(ts.c_str(), nullptr);
      std::string unesc; // undo xmlEscape
      for (std::size_t c = 0; c < file.size(); ++c) {
        static const char* ents[][2] = {{"&amp;", "&"}, {"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""}};
        bool hit = false;
        for (const auto& e : ents)
          if (file.compare(c, std::strlen(e[0]), e[0]) == 0) {
            unesc += e[1];
            c += std::strlen(e[0]) - 1;
            hit = true;
            break;
          }
        if (!hit) unesc += file[c];
      }
      if (t <= tMax) entries_.emplace_back(t, unesc);
    }
    pos = end;
  }
}

void PvdWriter::add(double time, const std::string& datasetPath) {
  const fs::path dir = fs::path(path_).parent_path();
  const fs::path rel = fs::path(datasetPath).lexically_proximate(dir.empty() ? fs::path(".") : dir);
  entries_.emplace_back(time, rel.generic_string());

  std::FILE* f = openForWrite(path_, "w");
  Closer closer{f};
  std::fprintf(f, "<?xml version=\"1.0\"?>\n");
  std::fprintf(f, "<VTKFile type=\"Collection\" version=\"1.0\">\n  <Collection>\n");
  for (const auto& e : entries_)
    std::fprintf(f, "    <DataSet timestep=\"%.17g\" part=\"0\" file=\"%s\"/>\n", e.first,
                 xmlEscape(e.second).c_str());
  std::fprintf(f, "  </Collection>\n</VTKFile>\n");
  if (std::ferror(f)) throw std::runtime_error("error writing '" + path_ + "'");
}

} // namespace dns
