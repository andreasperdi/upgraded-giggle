"""Kinematics, control and contact on the six-axis arm."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import rigidarm as ra
from rigidarm.kinematics import rotation_error
from rigidarm.robots import six_axis_arm
from rigidarm.spatial import rotation, skew

HOME = np.array([0.2, 0.6, 1.1, 0.1, 1.2, 0.3])


def test_jacobian_matches_finite_differences(robot, state):
    q, h = state[0], 1e-6
    _, J = ra.tool_jacobian(robot, q)
    R, _ = ra.tool_pose(robot, q)
    for i, d in enumerate(h * np.eye(robot.n)):
        (Ra, a), (Rb, b) = ra.tool_pose(robot, q + d), ra.tool_pose(robot, q - d)
        assert_allclose(J[3:, i], (a - b) / (2 * h), atol=1e-8)
        assert_allclose(skew(J[:3, i]), (Ra - Rb) @ R.T / (2 * h), atol=1e-8)


def test_inverse_kinematics_round_trip():
    arm, rng = six_axis_arm(), np.random.default_rng(3)
    for _ in range(20):
        R, p = ra.tool_pose(arm, HOME + rng.uniform(-0.4, 0.4, 6))
        q = ra.inverse_kinematics(arm, p, R, HOME)
        R1, p1 = ra.tool_pose(arm, q)
        assert_allclose(p1, p, atol=1e-9)
        assert_allclose(R1, R, atol=1e-9)


def test_unreachable_pose_raises():
    with pytest.raises(RuntimeError, match="inverse kinematics"):
        ra.inverse_kinematics(six_axis_arm(), np.array([5.0, 0, 0]), np.eye(3), HOME)


@pytest.mark.parametrize("angle", [0.0, 1e-12, 0.3, 3.0, np.pi])
def test_rotation_error_recovers_the_angle(angle):
    axis = np.array([2.0, -1.0, 2.0]) / 3
    error = rotation_error(np.eye(3), rotation(axis, angle))
    assert_allclose(np.linalg.norm(error), angle, atol=1e-7)
    assert_allclose(np.cross(error, axis), 0, atol=1e-7)


def swing(t):
    """Smooth reference: every joint oscillates about HOME."""
    A, w = 0.3, 2.0
    ones = np.ones(6)
    return (
        HOME + A * np.sin(w * t) * ones,
        A * w * np.cos(w * t) * ones,
        -A * w**2 * np.sin(w * t) * ones,
    )


def test_computed_torque_error_obeys_the_linear_law():
    """With a perfect model, e'' + 2 w e' + w^2 e = 0, so e = e0 (1 + w t) exp(-w t)."""
    arm, w = six_axis_arm(), 10.0
    e0 = np.array([0.1, -0.1, 0.05, 0.1, -0.05, 0.1])
    q, v, _ = swing(0.0)
    path = ra.simulate(
        arm, q - e0, v, 2e-3, 500, torque=ra.computed_torque(arm, swing, w), every=25
    )
    error = np.array([swing(t)[0] for t in path.t]) - path.q
    expected = (1 + w * path.t) * np.exp(-w * path.t)
    assert_allclose(error, expected[:, None] * e0, atol=1e-6)


def test_wrong_payload_degrades_computed_torque():
    def worst_error(actual):
        controller = ra.computed_torque(six_axis_arm(), swing, 10.0)
        q, v, _ = swing(0.0)
        path = ra.simulate(actual, q, v, 2e-3, 1000, torque=controller, every=10)
        return np.max(np.abs(path.q - np.array([swing(t)[0] for t in path.t])))

    assert worst_error(six_axis_arm()) < 1e-6
    assert worst_error(six_axis_arm(payload=2.0)) > 1e-2


def test_pd_with_gravity_compensation_settles_on_target():
    arm = six_axis_arm()
    target = HOME, np.zeros(6), np.zeros(6)
    kp = np.array([400.0, 600, 400, 40, 40, 2])
    kd = np.array([80.0, 120, 60, 4, 4, 0.1])
    controller = ra.pd_gravity(arm, lambda t: target, kp, kd)
    path = ra.simulate(arm, HOME + 0.1, np.zeros(6), 1e-3, 4000, torque=controller, every=4000)
    assert_allclose(path.q[-1], HOME, atol=1e-3)


def test_plane_force_directions_and_cone():
    plane = ra.Plane(height=0.1, friction=0.5)
    assert_allclose(plane.force(np.array([0, 0, 0.2]), np.zeros(3)), 0)
    force = plane.force(np.array([0, 0, 0.09]), np.array([0.3, -0.4, 0.0]))
    assert force[2] > 0 and force[0] < 0 and force[1] > 0
    assert np.hypot(*force[:2]) <= 0.5 * force[2]
    # A fast separation must not make the surface pull.
    assert plane.force(np.array([0, 0, 0.09]), np.array([0, 0, 100.0]))[2] == 0


def test_energy_change_equals_work_with_motors_and_contact():
    """dE/dt = (motor + contact torque) . v, integrated by Simpson's rule."""
    arm = six_axis_arm()
    _, start = ra.tool_pose(arm, HOME)
    plane = ra.Plane(height=start[2] + 0.002)
    motors = ra.computed_torque(arm, swing, 10.0)

    def torque(t, q, v):
        return motors(t, q, v) + plane.joint_torque(arm, q, v)

    q, v, _ = swing(0.0)
    path = ra.simulate(arm, q, v, 1.25e-4, 4000, torque=torque)
    power = np.array([torque(*s) @ s[2] for s in zip(path.t, path.q, path.v, strict=True)])
    h = path.t[1]
    work = h / 3 * (power[0] + power[-1] + 4 * power[1:-1:2].sum() + 2 * power[2:-1:2].sum())
    total = path.energy(arm).sum(axis=1)
    assert abs(total[-1] - total[0]) > 1.0
    assert_allclose(total[-1] - total[0], work, rtol=1e-6)
