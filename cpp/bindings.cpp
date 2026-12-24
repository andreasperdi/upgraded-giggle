#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "integrators.hpp"

namespace py = pybind11;
using namespace rigidarm;

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;

namespace {

void require_shape(const Array& array, std::vector<py::ssize_t> shape, const char* name) {
  bool matches = array.ndim() == static_cast<py::ssize_t>(shape.size());
  for (std::size_t i = 0; matches && i < shape.size(); ++i) matches = array.shape(i) == shape[i];
  if (!matches) throw std::invalid_argument(std::string(name) + " has the wrong shape");
}

template <std::size_t N>
std::array<double, N> block(const Array& array, int i) {
  std::array<double, N> out;
  const double* source = array.data() + N * i;
  std::copy(source, source + N, out.begin());
  return out;
}

std::unique_ptr<Dynamics> make(const IntArray& parent, const IntArray& type, const Array& axis,
                               const Array& position, const Array& rotation, const Array& subspace,
                               const Array& inertia, const Array& gravity) {
  if (parent.ndim() != 1 || type.ndim() != 1 || type.size() != parent.size())
    throw std::invalid_argument("parent and joint must be vectors of equal length");
  const py::ssize_t n = parent.size();
  require_shape(axis, {n, 3}, "axis");
  require_shape(position, {n, 3}, "position");
  require_shape(rotation, {n, 3, 3}, "rotation");
  require_shape(subspace, {n, 6}, "subspace");
  require_shape(inertia, {n, 6, 6}, "inertia");
  require_shape(gravity, {3}, "gravity");
  std::vector<Joint> joints;
  for (int i = 0; i < n; ++i)
    joints.push_back({parent.at(i), type.at(i) == 0, block<3>(axis, i), block<3>(position, i),
                      block<9>(rotation, i), block<6>(subspace, i), block<36>(inertia, i)});
  return std::make_unique<Dynamics>(std::move(joints), block<3>(gravity, 0));
}

Method parse_method(const std::string& name) {
  if (name == "euler") return Method::Euler;
  if (name == "semi_implicit") return Method::SemiImplicit;
  if (name == "rk4") return Method::RK4;
  if (name == "midpoint") return Method::Midpoint;
  throw std::invalid_argument("unknown method '" + name + "'");
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "Compiled rigid-body dynamics core";
  py::class_<Dynamics>(m, "Dynamics")
      .def(py::init(&make))
      .def("rnea",
           [](Dynamics& self, const Array& q, const Array& v, const Array& a) {
             const py::ssize_t n = self.size();
             require_shape(q, {n}, "q");
             require_shape(v, {n}, "v");
             require_shape(a, {n}, "a");
             py::array_t<double> tau(n);
             self.rnea(q.data(), v.data(), a.data(), tau.mutable_data());
             return tau;
           })
      .def("crba",
           [](Dynamics& self, const Array& q) {
             const py::ssize_t n = self.size();
             require_shape(q, {n}, "q");
             py::array_t<double> M({n, n});
             self.crba(q.data(), M.mutable_data());
             return M;
           })
      .def("aba",
           [](Dynamics& self, const Array& q, const Array& v, const Array& tau) {
             const py::ssize_t n = self.size();
             require_shape(q, {n}, "q");
             require_shape(v, {n}, "v");
             require_shape(tau, {n}, "tau");
             py::array_t<double> qdd(n);
             self.aba(q.data(), v.data(), tau.data(), qdd.mutable_data());
             return qdd;
           })
      .def("momentum_and_force",
           [](Dynamics& self, const Array& q, const Array& v) {
             const py::ssize_t n = self.size();
             require_shape(q, {n}, "q");
             require_shape(v, {n}, "v");
             py::array_t<double> p(n), force(n);
             self.momentum_and_force(q.data(), v.data(), p.mutable_data(), force.mutable_data());
             return py::make_tuple(p, force);
           })
      .def("rollout", [](Dynamics& self, const std::string& method, const Array& q0,
                         const Array& v0, const Array& tau, double h, long long steps,
                         long long every) {
        const py::ssize_t n = self.size();
        require_shape(q0, {n}, "q0");
        require_shape(v0, {n}, "v0");
        require_shape(tau, {n}, "tau");
        if (!(h > 0.0) || steps < 0 || every < 1)
          throw std::invalid_argument("need h > 0, steps >= 0 and every >= 1");
        const Method chosen = parse_method(method);
        std::vector<double> q(q0.data(), q0.data() + n), v(v0.data(), v0.data() + n);
        std::vector<double> torque(tau.data(), tau.data() + n), record;
        const long long evaluations =
            rollout(self, chosen, q, v, torque, h, steps, every, record);
        py::array_t<double> out({static_cast<py::ssize_t>(record.size()) / (2 * n), 2 * n});
        std::copy(record.begin(), record.end(), out.mutable_data());
        return py::make_tuple(out, evaluations);
      });
}
