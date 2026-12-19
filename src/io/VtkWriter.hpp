#pragma once
// VTK XML output for ParaView/VisIt: RectilinearGrid (.vtr) snapshots and a
// ParaView collection (.pvd) indexing them in time.
//
// The .vtr points are the grid faces (xf(0..n) per direction), so VTK cells are
// the finite-volume cells and all data is CellData at the cell centres:
//   addScalar(name, f)        cell-centred f as is; a face field is averaged
//                             to the centres along its staggered direction
//   addVector(name, u, v, w)  3 components, each averaged the same way
// Face averaging reads faces 0..n, so ghosts (boundary faces) must be filled.
//
// Format: appended raw binary (header_type UInt64, host byte order), arrays in
// real_t precision; FieldData TimeValue holds the time. Fields are copied to
// the host (Field::copyToHost), then averaged there.

#include "fields/Field.hpp"

#include <string>
#include <utility>
#include <vector>

namespace dns {

class VtrWriter {
public:
  explicit VtrWriter(const Grid& grid) : grid_(&grid) {}

  void addScalar(const std::string& name, const Field& f);
  void addVector(const std::string& name, const Field& x, const Field& y, const Field& z);
  void clear() { arrays_.clear(); }

  // Writes the registered arrays (current field values); creates parent
  // directories. Throws std::runtime_error if the file cannot be written.
  void write(const std::string& path, double time) const;

private:
  struct Array {
    std::string name;
    std::vector<const Field*> comps; // 1 or 3
  };
  const Grid* grid_;
  std::vector<Array> arrays_;
};

// .pvd collection, rewritten on every add() so it is valid while a run goes on.
// Dataset paths are stored relative to the .pvd file's directory.
class PvdWriter {
public:
  explicit PvdWriter(std::string path) : path_(std::move(path)) {}
  // Keeps the entries of an existing collection file with time <= tMax (a run
  // continued from a restart); no-op if the file does not exist.
  void resume(double tMax);
  void add(double time, const std::string& datasetPath);
  const std::string& path() const { return path_; }

private:
  std::string path_;
  std::vector<std::pair<double, std::string>> entries_;
};

} // namespace dns
