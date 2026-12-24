// Fixed-size 6D vectors and matrices. Layout: [angular, linear], row-major.
// The algorithms need only a handful of operations, so there is no Eigen dependency.
#pragma once

#include <array>
#include <cmath>

namespace rigidarm {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;
using Vec6 = std::array<double, 6>;
using Mat6 = std::array<double, 36>;

inline double dot(const Vec6& a, const Vec6& b) {
  double sum = 0.0;
  for (int i = 0; i < 6; ++i) sum += a[i] * b[i];
  return sum;
}

// y += s * x
inline void add_scaled(Vec6& y, double s, const Vec6& x) {
  for (int i = 0; i < 6; ++i) y[i] += s * x[i];
}

inline Vec6 multiply(const Mat6& A, const Vec6& x) {
  Vec6 y{};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) y[i] += A[6 * i + j] * x[j];
  return y;
}

inline Vec6 multiply_transposed(const Mat6& A, const Vec6& x) {
  Vec6 y{};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) y[j] += A[6 * i + j] * x[i];
  return y;
}

// target += X^T I X: moves an inertia from child to parent coordinates.
inline void add_congruence(Mat6& target, const Mat6& X, const Mat6& I) {
  Mat6 IX{};
  for (int i = 0; i < 6; ++i)
    for (int k = 0; k < 6; ++k)
      for (int j = 0; j < 6; ++j) IX[6 * i + j] += I[6 * i + k] * X[6 * k + j];
  for (int k = 0; k < 6; ++k)
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) target[6 * i + j] += X[6 * k + i] * IX[6 * k + j];
}

inline void add_cross(double* out, const double* a, const double* b) {
  out[0] += a[1] * b[2] - a[2] * b[1];
  out[1] += a[2] * b[0] - a[0] * b[2];
  out[2] += a[0] * b[1] - a[1] * b[0];
}

// v x m for motion vectors.
inline Vec6 cross_motion(const Vec6& v, const Vec6& m) {
  Vec6 out{};
  add_cross(&out[0], &v[0], &m[0]);
  add_cross(&out[3], &v[0], &m[3]);
  add_cross(&out[3], &v[3], &m[0]);
  return out;
}

// v x* f for force vectors.
inline Vec6 cross_force(const Vec6& v, const Vec6& f) {
  Vec6 out{};
  add_cross(&out[0], &v[0], &f[0]);
  add_cross(&out[0], &v[3], &f[3]);
  add_cross(&out[3], &v[0], &f[3]);
  return out;
}

inline Mat3 multiply(const Mat3& A, const Mat3& B) {
  Mat3 C{};
  for (int i = 0; i < 3; ++i)
    for (int k = 0; k < 3; ++k)
      for (int j = 0; j < 3; ++j) C[3 * i + j] += A[3 * i + k] * B[3 * k + j];
  return C;
}

// Rodrigues' formula for a unit axis.
inline Mat3 rotation(const Vec3& u, double angle) {
  const double s = std::sin(angle), c = std::cos(angle), k = 1.0 - c;
  return {c + k * u[0] * u[0],        k * u[0] * u[1] - s * u[2], k * u[0] * u[2] + s * u[1],
          k * u[1] * u[0] + s * u[2], c + k * u[1] * u[1],        k * u[1] * u[2] - s * u[0],
          k * u[2] * u[0] - s * u[1], k * u[2] * u[1] + s * u[0], c + k * u[2] * u[2]};
}

// X = [E 0; -E skew(p) E] with E = R^T.
inline Mat6 motion_transform(const Mat3& R, const Vec3& p) {
  Mat6 X{};
  for (int i = 0; i < 3; ++i) {
    const Vec3 e{R[i], R[3 + i], R[6 + i]};
    // Row i of -E skew(p) is p x e.
    double lower[3] = {0.0, 0.0, 0.0};
    add_cross(lower, p.data(), e.data());
    for (int j = 0; j < 3; ++j) {
      X[6 * i + j] = X[6 * (i + 3) + j + 3] = e[j];
      X[6 * (i + 3) + j] = lower[j];
    }
  }
  return X;
}

}  // namespace rigidarm
