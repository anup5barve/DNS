#pragma once
// Restart (checkpoint) files: the full state needed to continue a run.
//
// Binary, host byte order, one file per checkpoint:
//   "DNSRST01", int32 sizeof(real_t), nx, ny, nz, ng, field count, has-averages
//   double t, int64 steps
//   face coordinates of x, y, z (double, n+1 each)        grid check on reading
//   per field: int32 name length, name, int32 Loc, int64 count, real_t[count]
//              (the whole block, ghosts included)
//   PlaneAverages sums (stats/PlaneAverages.hpp) if present
//
// Writing is atomic for readers: the data goes to <path>.tmp, an existing
// <path> is renamed to <path>.prev (one older checkpoint kept), then <path>.tmp
// to <path>. A run killed while writing leaves the previous checkpoint intact.
// Data is copied through host buffers (Field::copyToHost), so GPU-resident
// managed pages are not migrated.

#include "fields/Field.hpp"
#include "stats/PlaneAverages.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace dns {

struct RestartInfo {
  double t = 0;
  std::int64_t steps = 0;
  bool hasAverages = false; // the file held plane averages
};

// avg may be null (no averages stored).
void writeRestart(const std::string& path, const Grid& grid, double t, std::int64_t steps,
                  const std::vector<const Field*>& fields, const PlaneAverages* avg);

// Reads into `fields`, matched by name and location; throws std::runtime_error
// if the file is unreadable, was written with another precision, grid (cell
// counts, ghost layers or face coordinates to 1e-10 relative) or field set.
// Averages are loaded into avg if both the file and avg have them.
RestartInfo readRestart(const std::string& path, const Grid& grid,
                        const std::vector<Field*>& fields, PlaneAverages* avg);

} // namespace dns
