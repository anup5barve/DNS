#include "io/Config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace dns {

namespace {

std::string trim(const std::string& s) {
  const auto b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const auto e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  return s;
}

bool validKey(const std::string& k) {
  if (k.empty()) return false;
  return std::all_of(k.begin(), k.end(), [](unsigned char c) {
    return std::isalnum(c) || c == '_' || c == '.' || c == '-';
  });
}

double parseFactor(const std::string& f, const std::string& whole) {
  const std::string s = trim(f);
  const std::string l = lower(s);
  if (l == "pi" || l == "+pi") return 3.14159265358979323846;
  if (l == "-pi") return -3.14159265358979323846;
  size_t pos = 0;
  double v = 0;
  try {
    v = std::stod(s, &pos);
  } catch (const std::exception&) {
    pos = 0;
  }
  if (s.empty() || pos != s.size()) throw std::invalid_argument("not a number: '" + whole + "'");
  return v;
}

} // namespace

double parseNumber(const std::string& text) {
  // Split on * and / (but not the sign or exponent of a number, e.g. 1e-3).
  double result = 1;
  char op = '*';
  size_t start = 0;
  for (size_t i = 0; i <= text.size(); ++i) {
    if (i < text.size() && text[i] != '*' && text[i] != '/') continue;
    const double v = parseFactor(text.substr(start, i - start), text);
    result = op == '*' ? result * v : result / v;
    if (i < text.size()) op = text[i];
    start = i + 1;
  }
  return result;
}

Config Config::fromFile(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open input file '" + path + "'");
  std::stringstream ss;
  ss << in.rdbuf();
  return fromString(ss.str(), path);
}

Config Config::fromString(const std::string& text, const std::string& source) {
  Config c;
  c.parse(text, source);
  return c;
}

void Config::parse(const std::string& text, const std::string& source) {
  std::istringstream in(text);
  std::string line;
  int lineNo = 0;
  while (std::getline(in, line)) {
    ++lineNo;
    const std::string where = source + ":" + std::to_string(lineNo);
    const auto hash = line.find('#');
    if (hash != std::string::npos) line.erase(hash);
    line = trim(line);
    if (line.empty()) continue;
    const auto eq = line.find('=');
    if (eq == std::string::npos)
      throw std::invalid_argument(where + ": expected 'key = value', got '" + line + "'");
    const std::string key = trim(line.substr(0, eq));
    if (!validKey(key)) throw std::invalid_argument(where + ": invalid key '" + key + "'");
    set(key, trim(line.substr(eq + 1)), where);
  }
}

void Config::set(const std::string& key, const std::string& value, const std::string& source) {
  if (!validKey(key)) throw std::invalid_argument(source + ": invalid key '" + key + "'");
  entries_[key] = Entry{value, source};
}

void Config::setArg(const std::string& arg) {
  const auto eq = arg.find('=');
  if (eq == std::string::npos)
    throw std::invalid_argument("command-line override '" + arg + "' is not key=value");
  set(trim(arg.substr(0, eq)), trim(arg.substr(eq + 1)), "<command line>");
}

const Config::Entry& Config::entry(const std::string& key) const {
  const auto it = entries_.find(key);
  if (it == entries_.end()) throw std::invalid_argument("missing required input key '" + key + "'");
  it->second.used = true;
  return it->second;
}

void Config::fail(const std::string& key, const std::string& msg) const {
  const Entry& e = entries_.at(key);
  throw std::invalid_argument(e.where + ": " + key + " = '" + e.value + "': " + msg);
}

std::string Config::getString(const std::string& key) const { return entry(key).value; }

std::string Config::getString(const std::string& key, const std::string& def) const {
  return has(key) ? getString(key) : def;
}

double Config::getDouble(const std::string& key) const {
  const std::string& v = entry(key).value;
  try {
    return parseNumber(v);
  } catch (const std::invalid_argument&) {
    fail(key, "expected a number");
  }
}

double Config::getDouble(const std::string& key, double def) const {
  return has(key) ? getDouble(key) : def;
}

int Config::getInt(const std::string& key) const {
  const double v = getDouble(key);
  if (v != std::floor(v) || std::abs(v) > std::numeric_limits<int>::max())
    fail(key, "expected an integer");
  return int(v);
}

int Config::getInt(const std::string& key, int def) const { return has(key) ? getInt(key) : def; }

bool Config::getBool(const std::string& key) const {
  const std::string v = lower(entry(key).value);
  if (v == "true" || v == "yes" || v == "on" || v == "1") return true;
  if (v == "false" || v == "no" || v == "off" || v == "0") return false;
  fail(key, "expected true|false");
}

bool Config::getBool(const std::string& key, bool def) const {
  return has(key) ? getBool(key) : def;
}

std::vector<std::string> Config::keys() const {
  std::vector<std::string> k;
  for (const auto& e : entries_) k.push_back(e.first);
  return k;
}

std::vector<std::string> Config::unusedKeys() const {
  std::vector<std::string> k;
  for (const auto& e : entries_)
    if (!e.second.used) k.push_back(e.first);
  return k;
}

std::string Config::dump() const {
  std::string s;
  for (const auto& e : entries_) s += e.first + " = " + e.second.value + "\n";
  return s;
}

} // namespace dns
