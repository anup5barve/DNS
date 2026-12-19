#pragma once
// Named collection of fields on one grid, in insertion order. Field addresses
// stay valid as fields are added.

#include "fields/Field.hpp"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace dns {

class FieldRegistry {
public:
  explicit FieldRegistry(const Grid& grid) : grid_(&grid) {}

  // Throws std::invalid_argument if the name is taken.
  Field& add(const std::string& name, Loc loc);

  // Adds "u", "v", "w" on FaceX, FaceY, FaceZ.
  void addVelocity();

  bool has(const std::string& name) const { return index_.count(name) != 0; }
  Field& get(const std::string& name); // throws std::out_of_range if absent
  const Field& get(const std::string& name) const;

  int size() const { return int(fields_.size()); }
  Field& operator[](int m) { return *fields_[m]; }
  const Field& operator[](int m) const { return *fields_[m]; }
  std::vector<std::string> names() const;

  void fillGhosts(); // every field

  const Grid& grid() const { return *grid_; }

private:
  const Grid* grid_;
  std::vector<std::unique_ptr<Field>> fields_;
  std::unordered_map<std::string, int> index_;
};

} // namespace dns
