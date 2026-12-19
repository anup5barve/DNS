#pragma once
// Low-storage Runge-Kutta time integration (time/TimeScheme.hpp) of a system
// dU/dt = F(U, t) whose state U is a set of fields.
//
// A system implements RkSystem:
//   state()   the fields advanced; only their active() points are updated.
//   addRhs()  out[m] += scale * F_m(state, t) over out[m].active(), reading the
//             state (ghosts filled). It must not modify the state: every
//             component of F is evaluated before any state field is updated.
//   endStage  hook after each stage's update (u += B q). It must leave the
//             state's ghosts filled; the default just fills them. The
//             fractional step projects here (solver/FractionalStep.hpp) and
//             may also modify the increments q.
//
// The integrator owns the increment registers q, one per state field, at the
// same location; they are (re)allocated when the state's layout changes.

#include "fields/Field.hpp"
#include "time/TimeScheme.hpp"

#include <memory>
#include <vector>

namespace dns {

struct RkStage {
  int index = 0;  // 0 .. count-1
  int count = 0;  // stages of the scheme
  real_t time = 0; // time of the updated state: t + C_{k+1} dt (t + dt after the last stage)
  real_t dt = 0;   // full step
  real_t b = 0;    // this stage did u += b * q
};

class RkSystem {
public:
  virtual ~RkSystem() = default;
  virtual std::vector<Field*> state() = 0;
  virtual void addRhs(real_t t, const std::vector<Field*>& out, real_t scale) = 0;
  virtual void endStage(const RkStage& stage, const std::vector<Field*>& q);
};

class TimeIntegrator {
public:
  explicit TimeIntegrator(TimeScheme scheme) : scheme_(scheme) {}

  TimeScheme scheme() const { return scheme_; }
  int stages() const;

  // Advances sys from t to t + dt. The state's ghosts must be filled on entry;
  // they are filled on exit.
  void step(RkSystem& sys, real_t t, real_t dt);

private:
  void allocate(const std::vector<Field*>& state);

  TimeScheme scheme_;
  std::vector<std::unique_ptr<Field>> q_;
};

} // namespace dns
