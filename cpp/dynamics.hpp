// Rigid-body algorithms. Same method as src/rigidarm/reference.py, compiled.
#pragma once

#include <vector>

#include "spatial.hpp"

namespace rigidarm {

struct Joint {
  int parent;
  bool revolute;
  Vec3 axis;
  Vec3 position;
  Mat3 rotation;
  Vec6 subspace;
  Mat6 inertia;
};

// Holds the robot and its scratch memory, so no algorithm allocates per call.
// The scratch memory makes one Dynamics object unsafe to share between threads.
class Dynamics {
 public:
  Dynamics(std::vector<Joint> joints, const Vec3& gravity);

  int size() const { return static_cast<int>(joints_.size()); }

  void rnea(const double* q, const double* v, const double* a, double* tau);
  void crba(const double* q, double* M);  // n x n, row-major
  void aba(const double* q, const double* v, const double* tau, double* qdd);
  void momentum_and_force(const double* q, const double* v, double* p, double* force);

  // Solves M(q) x = b by Cholesky factorisation. b and x may alias.
  void solve_mass(const double* q, const double* b, double* x);

 private:
  void update_transforms(const double* q);
  void update_velocity(int i, double rate);

  std::vector<Joint> joints_;
  Vec6 base_acceleration_;
  std::vector<Mat6> X_, IA_;
  std::vector<Vec6> v_, a_, f_, g_, w_, U_;
  std::vector<double> D_, u_, L_;
};

}  // namespace rigidarm
