"""Order of accuracy, conservation laws and geometric structure of the time steppers."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import rigidarm as ra
from rigidarm.robots import point_pendulum, rod_chain, six_axis_arm

Q0 = np.array([1.2, 0.8, 0.5])


@pytest.mark.parametrize(
    ("method", "order", "h"),
    [("euler", 1, 1e-4), ("semi_implicit", 1, 1e-4), ("midpoint", 2, 2e-3), ("rk4", 4, 2.5e-3)],
)
def test_order_of_accuracy(method, order, h):
    robot, v0, duration = rod_chain(3), np.zeros(3), 0.4

    def final(method, h):
        path, _ = ra.simulate_passive(robot, Q0, v0, h, round(duration / h), method)
        return np.concatenate([path.q[-1], path.v[-1]])

    exact = final("rk4", 1e-4)
    errors = [np.linalg.norm(final(method, step) - exact) for step in (h, h / 2)]
    assert_allclose(np.log2(errors[0] / errors[1]), order, atol=0.15)


@pytest.mark.parametrize("method", ["euler", "semi_implicit", "rk4", "midpoint"])
def test_compiled_rollout_matches_python(method):
    robot, tau = rod_chain(3), np.array([0.3, -0.2, 0.1])
    fast, _ = ra.simulate_passive(robot, Q0, [0.1, 0.2, 0.3], 2e-3, 200, method, tau, every=20)
    slow = ra.simulate(
        robot, Q0, [0.1, 0.2, 0.3], 2e-3, 200, method, torque=lambda t, q, v: tau, every=20
    )
    assert_allclose(fast.t, slow.t, atol=1e-14)
    assert_allclose(fast.q, slow.q, atol=1e-9)
    assert_allclose(fast.v, slow.v, atol=1e-9)


def _energy_error(method, h, duration, robot=None, q0=(2.0, 0.5)):
    robot = robot or point_pendulum([1.0, 1.0], [1.0, 1.0])
    every = round(0.1 / h)
    path, _ = ra.simulate_passive(
        robot, q0, np.zeros(robot.n), h, round(duration / h), method, every=every
    )
    total = path.energy(robot).sum(axis=1)
    return total - total[0]


def test_rk4_energy_error_shrinks_with_the_step():
    coarse = np.max(np.abs(_energy_error("rk4", 4e-3, 20.0)))
    fine = np.max(np.abs(_energy_error("rk4", 1e-3, 20.0)))
    assert fine < 1e-6
    assert coarse / fine > 4**4 / 2


def test_midpoint_energy_error_does_not_grow():
    error = np.abs(_energy_error("midpoint", 5e-3, 400.0))
    n = len(error) // 4
    assert error[-n:].max() < 2 * error[:n].max()


def test_rk4_energy_error_does_grow():
    error = np.abs(_energy_error("rk4", 1e-2, 400.0))
    n = len(error) // 4
    assert error[-n:].max() > 2 * error[:n].max()


def _step_jacobian(method, robot, q, p, h):
    """Derivative of one step as a map on canonical coordinates (q, p)."""

    def step(z):
        q, p = np.split(z, 2)
        v = np.linalg.solve(ra.mass_matrix(robot, q), p)
        path = ra.simulate(robot, q, v, h, 1, method)
        return np.concatenate([path.q[1], ra.mass_matrix(robot, path.q[1]) @ path.v[1]])

    z, e = np.concatenate([q, p]), 1e-3
    columns = [
        (8 * (step(z + d) - step(z - d)) - step(z + 2 * d) + step(z - 2 * d)) / (12 * e)
        for d in e * np.eye(2 * robot.n)
    ]
    return np.array(columns).T


def _symplectic_defect(method):
    robot, h = rod_chain(3, mass=3.0), 2e-2
    n = robot.n
    omega = np.block([[np.zeros((n, n)), np.eye(n)], [-np.eye(n), np.zeros((n, n))]])
    J = _step_jacobian(method, robot, Q0, ra.mass_matrix(robot, Q0) @ np.array([1.0, -1.0, 2.0]), h)
    return np.max(np.abs(J.T @ omega @ J - omega))


def test_only_the_midpoint_rule_is_symplectic():
    """A step map is symplectic when J^T Omega J = Omega."""
    midpoint = _symplectic_defect("midpoint")
    assert midpoint < 1e-7
    for method in ("euler", "semi_implicit", "rk4"):
        assert _symplectic_defect(method) > 30 * midpoint


def test_midpoint_conserves_momentum_about_the_vertical():
    """The first joint of the arm turns about gravity, so its momentum is constant."""
    robot = six_axis_arm()
    q, v = np.array([0.0, 0.6, 0.9, 0.2, 0.7, 0.0]), np.array([1.5, 0.2, -0.3, 0.1, 0.2, 0.3])
    drift = {}
    for method in ("midpoint", "rk4"):
        path, _ = ra.simulate_passive(robot, q, v, 2e-3, 300, method)
        momentum = [
            ra.momentum_and_force(robot, *s)[0][0] for s in zip(path.q, path.v, strict=True)
        ]
        drift[method] = np.max(np.abs(np.array(momentum) - momentum[0]))
    assert drift["midpoint"] < 1e-11
    assert drift["rk4"] > 10 * drift["midpoint"]


def test_midpoint_is_time_reversible():
    robot = rod_chain(3)
    there, _ = ra.simulate_passive(robot, Q0, np.zeros(3), 5e-3, 100, "midpoint")
    back, _ = ra.simulate_passive(robot, there.q[-1], -there.v[-1], 5e-3, 100, "midpoint")
    assert_allclose(back.q[-1], Q0, atol=1e-9)


@pytest.mark.parametrize("run", [ra.simulate, ra.simulate_passive])
def test_failures_are_reported_not_hidden(run):
    robot = rod_chain(3)
    with pytest.raises(RuntimeError, match="midpoint iteration"):
        run(robot, Q0, np.full(3, 50.0), 0.5, 50, "midpoint")
    with pytest.raises(ValueError, match="h > 0"):
        run(robot, Q0, np.zeros(3), -0.1, 10)
    with pytest.raises(ValueError, match="entries"):
        run(robot, Q0[:2], np.zeros(3), 0.1, 10)
