"""Collect the largest disagreement with every exact solution and external code.

The tests assert bounds; this script records the numbers quoted in the README.
"""

import mujoco
import numpy as np
import pinocchio as pin
from common import save_results
from scipy.special import ellipj, ellipk
from speed import pinocchio_model

import rigidarm as ra
from rigidarm import analytic
from rigidarm.mjcf import to_mjcf
from rigidarm.robots import (
    lagrange_top,
    point_pendulum,
    rod_chain,
    six_axis_arm,
    sliding_particle,
)

G = ra.STANDARD_GRAVITY


def pendulum():
    amplitude, length = 3.0, 0.8
    period = analytic.pendulum_period(amplitude, length)
    robot = point_pendulum([length], [2.0])
    path, _ = ra.simulate_passive(robot, [amplitude], [0.0], period / 2000, 4000)
    k = np.sin(amplitude / 2)
    phase = ellipk(k**2) + np.sqrt(G / length) * path.t
    exact = 2 * np.arcsin(k * ellipj(phase, k**2)[0])
    return np.max(np.abs(path.q[:, 0] - exact))


def double_pendulum():
    lengths, masses = [0.7, 1.1], [1.3, 0.6]
    robot = point_pendulum(lengths, masses)
    worst = 0.0
    for q, v in 2 * np.random.default_rng(0).normal(size=(1000, 2, 2)):
        exact = analytic.double_pendulum_acceleration(q, v, lengths, masses)
        error = np.linalg.norm(ra.acceleration(robot, q, v) - exact)
        worst = max(worst, error / np.linalg.norm(exact))
    return worst


def top():
    tilt, spin = 0.5, 120.0
    shape = {"mass": 0.3, "distance": 0.05, "transverse": 1.2e-3, "axial": 4e-4}
    rate = analytic.steady_precession(tilt, spin, **shape)
    v = [rate, 0.0, spin - rate * np.cos(tilt)]
    path, _ = ra.simulate_passive(lagrange_top(**shape), [0, tilt, 0], v, 1e-4, 20000, every=10)
    return np.max(np.abs(path.q[:, 1] - tilt))


def rebound():
    speed, robot = 0.5, sliding_particle(0.5, gravity=0.0)
    plane = ra.Plane(stiffness=1e4, dissipation=0.6)
    path = ra.simulate(
        robot,
        np.zeros(3),
        [0, 0, -speed],
        1e-5,
        4000,
        torque=lambda t, q, v: plane.joint_torque(robot, q, v),
    )
    exact = analytic.rebound_speed(speed, plane.dissipation)
    return abs(path.v[-1, 2] / exact - 1)


def other_codes():
    """Relative acceleration differences over random states of the six-axis arm."""
    arm = six_axis_arm(payload=1.5)
    model, data = pinocchio_model(pin, arm)
    mj_model = mujoco.MjModel.from_xml_string(to_mjcf(arm))
    mj_data = mujoco.MjData(mj_model)
    worst = np.zeros(2)
    for q, v, tau in np.random.default_rng(1).normal(size=(1000, 3, 6)):
        ours = ra.acceleration(arm, q, v, tau)
        mj_data.qpos, mj_data.qvel, mj_data.qfrc_applied = q, v, tau
        mujoco.mj_forward(mj_model, mj_data)
        theirs = pin.aba(model, data, q, v, tau), mj_data.qacc
        worst = np.maximum(worst, [np.linalg.norm(ours - a) / np.linalg.norm(a) for a in theirs])
    return worst


def momentum():
    """Drift of the momentum about the vertical, relative to its value, on a spinning arm."""
    arm = six_axis_arm()
    q, v = np.array([0.0, 0.6, 0.9, 0.2, 0.7, 0.0]), np.array([1.5, 0.2, -0.3, 0.1, 0.2, 0.3])
    drift = {}
    for method in ("midpoint", "rk4"):
        path, _ = ra.simulate_passive(arm, q, v, 2e-3, 300, method)
        p = np.array(
            [ra.momentum_and_force(arm, *s)[0][0] for s in zip(path.q, path.v, strict=True)]
        )
        drift[method] = np.max(np.abs(p / p[0] - 1))
    return drift


def reference_implementation():
    chain = rod_chain(6)
    worst = 0.0
    for q, v, tau in np.random.default_rng(2).normal(size=(200, 3, 6)):
        a = ra.acceleration(chain, q, v, tau)
        b = ra.acceleration(chain, q, v, tau, backend="python")
        worst = max(worst, np.linalg.norm(a - b) / np.linalg.norm(b))
    return worst


def main():
    pinocchio, mujoco_ = other_codes()
    checks = {
        "pendulum_angle_error_rad": pendulum(),
        "double_pendulum_relative_error": double_pendulum(),
        "top_tilt_drift_rad": top(),
        "rebound_speed_relative_error": rebound(),
        "pinocchio_relative_difference": pinocchio,
        "mujoco_relative_difference": mujoco_,
        "numpy_vs_cpp_relative_difference": reference_implementation(),
        "vertical_momentum_relative_drift": momentum(),
    }
    versions = {"mujoco": mujoco.__version__, "pinocchio": pin.__version__}
    save_results("validation", {"versions": versions, "checks": checks})
    print(checks)


if __name__ == "__main__":
    main()
