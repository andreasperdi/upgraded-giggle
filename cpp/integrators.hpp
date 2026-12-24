// Time stepping under a constant joint torque, for long runs and convergence studies.
#pragma once

#include <vector>

#include "dynamics.hpp"

namespace rigidarm {

enum class Method { Euler, SemiImplicit, RK4, Midpoint };

// Advances q and v by `steps` steps of size h. Rows of size 2n ([q, v]) are appended
// to `record` at the start and after every `every` steps. Returns the number of
// dynamics evaluations (for the midpoint rule, the number of solver iterations).
long long rollout(Dynamics& robot, Method method, std::vector<double>& q, std::vector<double>& v,
                  const std::vector<double>& tau, double h, long long steps, long long every,
                  std::vector<double>& record);

}  // namespace rigidarm
