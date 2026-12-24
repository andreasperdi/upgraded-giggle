#include "dynamics.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace rigidarm {

Dynamics::Dynamics(std::vector<Joint> joints, const Vec3& gravity)
    : joints_(std::move(joints)),
      base_acceleration_{0.0, 0.0, 0.0, -gravity[0], -gravity[1], -gravity[2]} {
  const std::size_t n = joints_.size();
  for (std::size_t i = 0; i < n; ++i)
    if (joints_[i].parent < -1 || joints_[i].parent >= static_cast<int>(i))
      throw std::invalid_argument("parents must come before their children");
  X_.resize(n);
  IA_.resize(n);
  for (auto* vectors : {&v_, &a_, &f_, &g_, &w_, &U_}) vectors->resize(n);
  D_.resize(n);
  u_.resize(n);
  L_.resize(n * n);
}

void Dynamics::update_transforms(const double* q) {
  for (int i = 0; i < size(); ++i) {
    const Joint& joint = joints_[i];
    if (joint.revolute) {
      X_[i] = motion_transform(multiply(joint.rotation, rotation(joint.axis, q[i])),
                               joint.position);
    } else {
      Vec3 p = joint.position;
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) p[r] += joint.rotation[3 * r + c] * joint.axis[c] * q[i];
      X_[i] = motion_transform(joint.rotation, p);
    }
  }
}

void Dynamics::update_velocity(int i, double rate) {
  const int parent = joints_[i].parent;
  v_[i] = parent >= 0 ? multiply(X_[i], v_[parent]) : Vec6{};
  add_scaled(v_[i], rate, joints_[i].subspace);
}

void Dynamics::rnea(const double* q, const double* v, const double* a, double* tau) {
  update_transforms(q);
  for (int i = 0; i < size(); ++i) {
    const Joint& joint = joints_[i];
    update_velocity(i, v[i]);
    a_[i] = multiply(X_[i], joint.parent >= 0 ? a_[joint.parent] : base_acceleration_);
    add_scaled(a_[i], a[i], joint.subspace);
    add_scaled(a_[i], v[i], cross_motion(v_[i], joint.subspace));
    f_[i] = multiply(joint.inertia, a_[i]);
    add_scaled(f_[i], 1.0, cross_force(v_[i], multiply(joint.inertia, v_[i])));
  }
  for (int i = size() - 1; i >= 0; --i) {
    tau[i] = dot(joints_[i].subspace, f_[i]);
    const int parent = joints_[i].parent;
    if (parent >= 0) add_scaled(f_[parent], 1.0, multiply_transposed(X_[i], f_[i]));
  }
}

void Dynamics::crba(const double* q, double* M) {
  const int n = size();
  update_transforms(q);
  for (int i = 0; i < n; ++i) IA_[i] = joints_[i].inertia;
  for (int i = 0; i < n * n; ++i) M[i] = 0.0;
  for (int i = n - 1; i >= 0; --i) {
    if (joints_[i].parent >= 0) add_congruence(IA_[joints_[i].parent], X_[i], IA_[i]);
    Vec6 force = multiply(IA_[i], joints_[i].subspace);
    M[i * n + i] = dot(joints_[i].subspace, force);
    for (int j = i; joints_[j].parent >= 0;) {
      force = multiply_transposed(X_[j], force);
      j = joints_[j].parent;
      M[i * n + j] = M[j * n + i] = dot(joints_[j].subspace, force);
    }
  }
}

void Dynamics::aba(const double* q, const double* v, const double* tau, double* qdd) {
  update_transforms(q);
  // a_ holds the velocity-product accelerations, f_ the articulated bias forces.
  for (int i = 0; i < size(); ++i) {
    const Joint& joint = joints_[i];
    update_velocity(i, v[i]);
    a_[i] = Vec6{};
    add_scaled(a_[i], v[i], cross_motion(v_[i], joint.subspace));
    IA_[i] = joint.inertia;
    f_[i] = cross_force(v_[i], multiply(joint.inertia, v_[i]));
  }
  for (int i = size() - 1; i >= 0; --i) {
    const Joint& joint = joints_[i];
    U_[i] = multiply(IA_[i], joint.subspace);
    D_[i] = dot(joint.subspace, U_[i]);
    if (!(D_[i] > 0.0))
      throw std::invalid_argument("joint " + std::to_string(i) +
                                  ": articulated inertia is not positive "
                                  "(massless subtree or non-finite state)");
    u_[i] = tau[i] - dot(joint.subspace, f_[i]);
    if (joint.parent < 0) continue;
    Mat6 Ia = IA_[i];
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 6; ++c) Ia[6 * r + c] -= U_[i][r] * U_[i][c] / D_[i];
    Vec6 pa = f_[i];
    add_scaled(pa, 1.0, multiply(Ia, a_[i]));
    add_scaled(pa, u_[i] / D_[i], U_[i]);
    add_congruence(IA_[joint.parent], X_[i], Ia);
    add_scaled(f_[joint.parent], 1.0, multiply_transposed(X_[i], pa));
  }
  for (int i = 0; i < size(); ++i) {
    const Joint& joint = joints_[i];
    add_scaled(a_[i], 1.0,
               multiply(X_[i], joint.parent >= 0 ? a_[joint.parent] : base_acceleration_));
    qdd[i] = (u_[i] - dot(U_[i], a_[i])) / D_[i];
    add_scaled(a_[i], qdd[i], joint.subspace);
  }
}

void Dynamics::momentum_and_force(const double* q, const double* v, double* p, double* force) {
  update_transforms(q);
  Vec6 field = base_acceleration_;
  for (double& x : field) x = -x;
  for (int i = 0; i < size(); ++i) {
    const Joint& joint = joints_[i];
    update_velocity(i, v[i]);
    g_[i] = multiply(X_[i], joint.parent >= 0 ? g_[joint.parent] : field);
    f_[i] = multiply(joint.inertia, v_[i]);  // momentum of the link, then of its subtree
    w_[i] = multiply(joint.inertia, g_[i]);  // weight of the link, then of its subtree
  }
  for (int i = size() - 1; i >= 0; --i) {
    const Joint& joint = joints_[i];
    p[i] = dot(joint.subspace, f_[i]);
    force[i] = dot(cross_motion(v_[i], joint.subspace), f_[i]) + dot(joint.subspace, w_[i]);
    if (joint.parent < 0) continue;
    add_scaled(f_[joint.parent], 1.0, multiply_transposed(X_[i], f_[i]));
    add_scaled(w_[joint.parent], 1.0, multiply_transposed(X_[i], w_[i]));
  }
}

void Dynamics::solve_mass(const double* q, const double* b, double* x) {
  const int n = size();
  crba(q, L_.data());
  for (int j = 0; j < n; ++j) {
    for (int k = 0; k < j; ++k)
      for (int i = j; i < n; ++i) L_[i * n + j] -= L_[i * n + k] * L_[j * n + k];
    if (!(L_[j * n + j] > 0.0)) throw std::runtime_error("mass matrix is not positive definite");
    const double pivot = std::sqrt(L_[j * n + j]);
    for (int i = j; i < n; ++i) L_[i * n + j] /= pivot;
  }
  for (int i = 0; i < n; ++i) {
    double sum = b[i];
    for (int k = 0; k < i; ++k) sum -= L_[i * n + k] * x[k];
    x[i] = sum / L_[i * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    double sum = x[i];
    for (int k = i + 1; k < n; ++k) sum -= L_[k * n + i] * x[k];
    x[i] = sum / L_[i * n + i];
  }
}

}  // namespace rigidarm
