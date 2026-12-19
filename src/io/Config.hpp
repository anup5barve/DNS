#pragma once
// Run configuration: `key = value` input files plus command-line overrides.
//
//   # comment (also after a value)
//   nx        = 64
//   lx        = 2*pi          numbers may be products/quotients with `pi`
//   advection = quick
//
// Keys are case-sensitive; a later definition replaces an earlier one, so
// command-line `key=value` arguments (set()/setArg() after reading the file)
// override the file. Every getter marks its key as used; unusedKeys() lists
// the rest, which catches typos. Errors (missing key, malformed value) throw
// std::invalid_argument naming the key and where it was defined.

#include <map>
#include <string>
#include <vector>

namespace dns {

class Config {
public:
  Config() = default;

  static Config fromFile(const std::string& path); // throws std::runtime_error if unreadable
  static Config fromString(const std::string& text, const std::string& source = "<string>");

  // Adds the `key = value` lines of `text`; `source` names it in error messages.
  void parse(const std::string& text, const std::string& source);

  void set(const std::string& key, const std::string& value, const std::string& source = "<set>");
  void setArg(const std::string& arg); // "key=value", from the command line

  bool has(const std::string& key) const { return entries_.count(key) != 0; }

  // Without a default the key is required.
  std::string getString(const std::string& key) const;
  std::string getString(const std::string& key, const std::string& def) const;
  double getDouble(const std::string& key) const;
  double getDouble(const std::string& key, double def) const;
  int getInt(const std::string& key) const;
  int getInt(const std::string& key, int def) const;
  bool getBool(const std::string& key) const; // true|false|yes|no|on|off|1|0
  bool getBool(const std::string& key, bool def) const;

  std::vector<std::string> keys() const;
  std::vector<std::string> unusedKeys() const;

  // All entries as `key = value` lines, sorted by key.
  std::string dump() const;

private:
  struct Entry {
    std::string value, where; // where: "file:line" or "<command line>"
    mutable bool used = false;
  };
  const Entry& entry(const std::string& key) const;
  [[noreturn]] void fail(const std::string& key, const std::string& msg) const;

  std::map<std::string, Entry> entries_;
};

// Parses a number, optionally a product/quotient of numbers and `pi`
// ("2*pi", "pi/2", "0.5*pi"). Throws std::invalid_argument.
double parseNumber(const std::string& text);

} // namespace dns
