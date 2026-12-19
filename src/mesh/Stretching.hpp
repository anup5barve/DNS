#pragma once
// 1-D face distributions on [x0, x1]: uniform, tanh, geometric.
//
// Tanh (s = i/n, eta = (x - x0)/(x1 - x0)):
//   Both : eta = 1/2 (1 + tanh(beta (2s - 1)) / tanh(beta))   fine at both ends
//   Lower: eta = 1 + tanh(beta (s - 1)) / tanh(beta)           fine at x0
//   Upper: eta = tanh(beta s) / tanh(beta)                     fine at x1
//
// Geometric: cell c has width proportional to ratio^e(c), moving away from the
// clustered end(s):
//   Lower: e = c,  Upper: e = n-1-c,  Both: e = min(c, n-1-c)
// ratio > 1 clusters cells at the chosen end(s); ratio < 1 does the opposite.
//
// Coordinates are computed in double regardless of real_t.

#include <string>
#include <vector>

namespace dns {

enum class StretchType { Uniform, Tanh, Geometric };
enum class Cluster { Both, Lower, Upper };

struct Stretching {
  StretchType type = StretchType::Uniform;
  Cluster cluster = Cluster::Both;
  double beta = 2.0;   // Tanh: clustering strength, > 0
  double ratio = 1.05; // Geometric: width ratio of neighbouring cells, > 0
};

// n+1 strictly increasing face coordinates with faces[0] == x0, faces[n] == x1.
// Throws std::invalid_argument on bad parameters.
std::vector<double> stretchedFaces(int n, double x0, double x1, const Stretching& s);

StretchType stretchTypeFromString(const std::string& name); // uniform | tanh | geometric
Cluster clusterFromString(const std::string& name);         // both | lower | upper
const char* toString(StretchType t);
const char* toString(Cluster c);

} // namespace dns
