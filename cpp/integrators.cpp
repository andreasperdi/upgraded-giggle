#include "integrators.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rigidarm {
namespace {

constexpr int kMaxIterations = 100;
constexpr double kTolerance = 1e-13;

using State = std::vector<double>;

struct Stepper {
  Dynamics& robot;
  const State& tau;
  double h;
  int n = robot.size();
  long long evaluations = 0;
  State a = State(n), qs = State(n), vs = State(n), dq = State(n), dv = State(n);
  State p = State(n), force = State(n), scratch = State(n), next = State(n);

  Stepper(Dynamics& r, const State& t, double step) : robot(r), tau(t), h(step) {}

  void acceleration(const State& q, const State& v) {
    robot.aba(q.data(), v.data(), tau.data(), a.data());
    ++evaluations;
  }

  void euler(State& q, State& v) {
    acceleration(q, v);
    for (int i = 0; i < n; ++i) {
      q[i] += h * v[i];
      v[i] += h * a[i];
    }
  }

  void semi_implicit(State& q, State& v) {
    acceleration(q, v);
    for (int i = 0; i < n; ++i) {
      v[i] += h * a[i];
      q[i] += h * v[i];
    }
  }

  void rk4(State& q, State& v) {
    static constexpr double node[4] = {0.0, 0.5, 0.5, 1.0};
    static constexpr double weight[4] = {1.0 / 6, 1.0 / 3, 1.0 / 3, 1.0 / 6};
    std::fill(dq.begin(), dq.end(), 0.0);
    std::fill(dv.begin(), dv.end(), 0.0);
    qs = q;
    vs = v;
    for (int stage = 0; stage < 4; ++stage) {
      acceleration(qs, vs);
      for (int i = 0; i < n; ++i) {
        dq[i] += weight[stage] * vs[i];
        dv[i] += weight[stage] * a[i];
      }
      if (stage == 3) break;
      const double c = node[stage + 1] * h;
      for (int i = 0; i < n; ++i) {
        qs[i] = q[i] + c * vs[i];
        vs[i] = v[i] + c * a[i];
      }
    }
    for (int i = 0; i < n; ++i) {
      q[i] += h * dq[i];
      v[i] += h * dv[i];
    }
  }

  // Implicit midpoint rule on Hamilton's equations. `p` carries over between steps.
  void midpoint(State& q, State& v) {
    vs = v;
    for (int iteration = 0;; ++iteration) {
      if (iteration == kMaxIterations)
        throw std::runtime_error("midpoint iteration did not converge: reduce the time step");
      for (int i = 0; i < n; ++i) qs[i] = q[i] + 0.5 * h * vs[i];
      robot.momentum_and_force(qs.data(), vs.data(), scratch.data(), force.data());
      for (int i = 0; i < n; ++i) scratch[i] = p[i] + 0.5 * h * (force[i] + tau[i]);
      robot.solve_mass(qs.data(), scratch.data(), next.data());
      ++evaluations;
      double change = 0.0, scale = 1.0;
      for (int i = 0; i < n; ++i) {
        change = std::max(change, std::abs(next[i] - vs[i]));
        scale = std::max(scale, std::abs(next[i]));
        if (!std::isfinite(next[i])) throw std::runtime_error("midpoint iteration diverged");
      }
      vs = next;
      if (change <= kTolerance * scale) break;
    }
    for (int i = 0; i < n; ++i) qs[i] = q[i] + 0.5 * h * vs[i];
    robot.momentum_and_force(qs.data(), vs.data(), scratch.data(), force.data());
    for (int i = 0; i < n; ++i) {
      q[i] += h * vs[i];
      p[i] += h * (force[i] + tau[i]);
    }
    robot.solve_mass(q.data(), p.data(), v.data());
  }
};

}  // namespace

long long rollout(Dynamics& robot, Method method, State& q, State& v, const State& tau, double h,
                  long long steps, long long every, State& record) {
  Stepper stepper(robot, tau, h);
  const auto save = [&] {
    record.insert(record.end(), q.begin(), q.end());
    record.insert(record.end(), v.begin(), v.end());
  };
  if (method == Method::Midpoint)
    robot.momentum_and_force(q.data(), v.data(), stepper.p.data(), stepper.force.data());
  save();
  for (long long step = 1; step <= steps; ++step) {
    switch (method) {
      case Method::Euler: stepper.euler(q, v); break;
      case Method::SemiImplicit: stepper.semi_implicit(q, v); break;
      case Method::RK4: stepper.rk4(q, v); break;
      case Method::Midpoint: stepper.midpoint(q, v); break;
    }
    for (int i = 0; i < stepper.n; ++i)
      if (!std::isfinite(q[i]) || !std::isfinite(v[i]))
        throw std::runtime_error("the state diverged: reduce the time step");
    if (step % every == 0) save();
  }
  return stepper.evaluations;
}

}  // namespace rigidarm
