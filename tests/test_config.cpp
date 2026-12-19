#include "io/Config.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>

using namespace dns;

namespace {

// Message of the std::invalid_argument thrown by f.
template <class F> std::string errorOf(F f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "(no exception)";
}

} // namespace

TEST(Config, ParsesKeyValueLines) {
  const Config c = Config::fromString(R"(
# comment line
  nx   =  64        # trailing comment
name = taylor_green_2d
flag = Yes
x  = -1.5e-3
nx = 128            # later definition wins
empty =
)", "test.in");
  EXPECT_EQ(c.getInt("nx"), 128);
  EXPECT_EQ(c.getString("name"), "taylor_green_2d");
  EXPECT_TRUE(c.getBool("flag"));
  EXPECT_DOUBLE_EQ(c.getDouble("x"), -1.5e-3);
  EXPECT_EQ(c.getString("empty"), "");
  EXPECT_EQ(c.getInt("missing", 7), 7);
  EXPECT_FALSE(c.getBool("missing", false));
  EXPECT_EQ(c.getString("missing", "dflt"), "dflt");
}

TEST(Config, PiExpressions) {
  const double pi = 3.14159265358979323846;
  EXPECT_DOUBLE_EQ(parseNumber("pi"), pi);
  EXPECT_DOUBLE_EQ(parseNumber("2*pi"), 2 * pi);
  EXPECT_DOUBLE_EQ(parseNumber(" 2 * pi / 64 "), 2 * pi / 64);
  EXPECT_DOUBLE_EQ(parseNumber("-pi/2"), -pi / 2);
  EXPECT_DOUBLE_EQ(parseNumber("1e-3*4"), 4e-3);
  EXPECT_THROW(parseNumber("2pi"), std::invalid_argument);
  EXPECT_THROW(parseNumber("3*"), std::invalid_argument);
  EXPECT_THROW(parseNumber(""), std::invalid_argument);
}

TEST(Config, CommandLineOverrides) {
  Config c = Config::fromString("nu = 0.01\nadvection = central2\n");
  c.setArg("nu=0.02");
  c.setArg(" advection = quick ");
  c.setArg("t_end=1");
  EXPECT_DOUBLE_EQ(c.getDouble("nu"), 0.02);
  EXPECT_EQ(c.getString("advection"), "quick");
  EXPECT_DOUBLE_EQ(c.getDouble("t_end"), 1);
  EXPECT_THROW(c.setArg("novalue"), std::invalid_argument);
  EXPECT_THROW(c.setArg("bad key=1"), std::invalid_argument);
}

TEST(Config, ErrorsNameKeyAndLocation) {
  const Config c = Config::fromString("a = 1\nb = abc\nc = 2.5\nd = maybe\n", "run.in");
  EXPECT_NE(errorOf([&] { c.getDouble("b"); }).find("run.in:2"), std::string::npos);
  EXPECT_NE(errorOf([&] { c.getInt("c"); }).find("integer"), std::string::npos);
  EXPECT_NE(errorOf([&] { c.getBool("d"); }).find("run.in:4"), std::string::npos);
  EXPECT_NE(errorOf([&] { c.getString("zz"); }).find("'zz'"), std::string::npos);
  EXPECT_NE(errorOf([] { Config::fromString("x 1\n", "f.in"); }).find("f.in:1"), std::string::npos);
  EXPECT_THROW(Config::fromFile("/nonexistent/path.in"), std::runtime_error);
}

TEST(Config, UnusedKeys) {
  const Config c = Config::fromString("used = 1\ntypo_key = 2\n");
  c.getInt("used");
  c.getInt("absent", 0);
  ASSERT_EQ(c.unusedKeys().size(), 1u);
  EXPECT_EQ(c.unusedKeys()[0], "typo_key");
  EXPECT_EQ(c.dump(), "typo_key = 2\nused = 1\n");
}
