#include "fields/FieldRegistry.hpp"

#include <stdexcept>

namespace dns {

Field& FieldRegistry::add(const std::string& name, Loc loc) {
  if (has(name)) throw std::invalid_argument("FieldRegistry: duplicate field '" + name + "'");
  fields_.push_back(std::make_unique<Field>(*grid_, name, loc));
  index_[name] = int(fields_.size()) - 1;
  return *fields_.back();
}

void FieldRegistry::addVelocity() {
  add("u", Loc::FaceX);
  add("v", Loc::FaceY);
  add("w", Loc::FaceZ);
}

Field& FieldRegistry::get(const std::string& name) {
  const auto it = index_.find(name);
  if (it == index_.end()) throw std::out_of_range("FieldRegistry: no field '" + name + "'");
  return *fields_[it->second];
}

const Field& FieldRegistry::get(const std::string& name) const {
  return const_cast<FieldRegistry*>(this)->get(name);
}

std::vector<std::string> FieldRegistry::names() const {
  std::vector<std::string> out;
  for (const auto& f : fields_) out.push_back(f->name());
  return out;
}

void FieldRegistry::fillGhosts() {
  for (auto& f : fields_) f->fillGhosts();
}

} // namespace dns
