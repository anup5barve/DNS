#include "time/TimeIntegrator.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

namespace dns {

namespace rkimpl {
// Named (not anonymous): encloses CUDA extended lambdas (core/Backend.hpp).

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  return s;
}

// q = a q over r (a = 0 sets zero, so stale or uninitialised values never leak in).
void scaleField(Field& q, real_t a, const Range3& r) {
  const FieldView Q = q.view();
  if (a == 0) parallel_for(r, DNS_LAMBDA(int i, int j, int k) { Q(i, j, k) = 0; });
  else parallel_for(r, DNS_LAMBDA(int i, int j, int k) { Q(i, j, k) *= a; });
}

// u += b q over u.active().
void axpy(Field& u, real_t b, const Field& q) {
  const FieldView U = u.view();
  const ConstFieldView Q = q.view();
  parallel_for(u.active(), DNS_LAMBDA(int i, int j, int k) { U(i, j, k) += b * Q(i, j, k); });
}

template <class S>
void stepT(RkSystem& sys, const std::vector<Field*>& u, const std::vector<Field*>& q, real_t t,
           real_t dt) {
  for (int k = 0; k < S::stages; ++k) {
    for (size_t m = 0; m < u.size(); ++m) scaleField(*q[m], S::A[k], u[m]->active());
    sys.addRhs(t + S::C[k] * dt, q, dt);
    for (size_t m = 0; m < u.size(); ++m) axpy(*u[m], S::B[k], *q[m]);

    RkStage st;
    st.index = k;
    st.count = S::stages;
    st.time = t + (k + 1 < S::stages ? S::C[k + 1] : real_t(1)) * dt;
    st.dt = dt;
    st.b = S::B[k];
    sys.endStage(st, q);
  }
}

} // namespace rkimpl

using namespace rkimpl;

TimeScheme timeSchemeFromString(const std::string& name) {
  const std::string s = lower(name);
  if (s == "rk2") return TimeScheme::RK2;
  if (s == "rk3") return TimeScheme::RK3;
  throw std::invalid_argument("unknown time scheme '" + name + "' (rk2|rk3)");
}

const char* toString(TimeScheme s) {
  switch (s) {
  case TimeScheme::RK2: return "rk2";
  case TimeScheme::RK3: return "rk3";
  }
  return "?";
}

void RkSystem::endStage(const RkStage& /*stage*/, const std::vector<Field*>& /*q*/) {
  for (Field* f : state()) f->fillGhosts();
}

int TimeIntegrator::stages() const {
  return dispatchTimeScheme(scheme_, [](auto s) { return decltype(s)::stages; });
}

void TimeIntegrator::allocate(const std::vector<Field*>& state) {
  bool same = q_.size() == state.size();
  for (size_t m = 0; same && m < state.size(); ++m)
    same = &q_[m]->grid() == &state[m]->grid() && q_[m]->loc() == state[m]->loc();
  if (same) return;
  q_.clear();
  for (const Field* f : state)
    q_.push_back(std::make_unique<Field>(f->grid(), f->name() + "_rkq", f->loc()));
}

void TimeIntegrator::step(RkSystem& sys, real_t t, real_t dt) {
  const std::vector<Field*> u = sys.state();
  allocate(u);
  std::vector<Field*> q;
  for (auto& f : q_) q.push_back(f.get());
  dispatchTimeScheme(scheme_, [&](auto s) { stepT<decltype(s)>(sys, u, q, t, dt); });
}

} // namespace dns
