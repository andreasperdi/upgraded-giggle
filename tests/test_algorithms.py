"""Identities that must hold for any robot, on both backends."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import rigidarm as ra
from rigidarm.kinematics import link_frames

both = pytest.mark.parametrize("backend", ["cpp", "python"])


def test_backends_agree(robot, state):
    q, v, tau = state
    for function, args in [
        (ra.inverse_dynamics, (q, v, tau)),
        (ra.mass_matrix, (q,)),
        (ra.acceleration, (q, v, tau)),
        (ra.momentum_and_force, (q, v)),
    ]:
        assert_allclose(
            function(robot, *args), function(robot, *args, backend="python"), rtol=1e-10, atol=1e-11
        )


@both
def test_forward_dynamics_inverts_inverse_dynamics(robot, state, backend):
    q, v, tau = state
    a = ra.acceleration(robot, q, v, tau, backend)
    assert_allclose(ra.inverse_dynamics(robot, q, v, a, backend), tau, atol=1e-10)


@both
def test_forward_dynamics_matches_mass_matrix_solve(robot, state, backend):
    q, v, tau = state
    bias = ra.inverse_dynamics(robot, q, v, np.zeros(robot.n), backend)
    expected = np.linalg.solve(ra.mass_matrix(robot, q, backend), tau - bias)
    assert_allclose(ra.acceleration(robot, q, v, tau, backend), expected, rtol=1e-8, atol=1e-9)


def test_mass_matrix_is_symmetric_positive_definite(robot, state):
    M = ra.mass_matrix(robot, state[0])
    assert_allclose(M, M.T, atol=1e-14)
    assert np.linalg.eigvalsh(M)[0] > 0


def test_kinetic_energy_matches_mass_matrix(robot, state):
    q, v, _ = state
    kinetic, _ = ra.energy(robot, q, v)
    assert_allclose(kinetic, 0.5 * v @ ra.mass_matrix(robot, q) @ v, rtol=1e-12)


def test_potential_energy_matches_centres_of_mass(robot, state):
    q = state[0]
    height = 0.0
    for (R, p), m, c in zip(link_frames(robot, q), robot.mass, robot.com, strict=True):
        height -= m * robot.gravity @ (p + R @ c)
    assert_allclose(ra.energy(robot, q, np.zeros(robot.n))[1], height, rtol=1e-12)


@both
def test_momentum_and_force_are_lagrangian_derivatives(robot, state, backend):
    q, v, _ = state
    p, force = ra.momentum_and_force(robot, q, v, backend)
    assert_allclose(p, ra.mass_matrix(robot, q) @ v, rtol=1e-11, atol=1e-12)

    def lagrangian(q):
        kinetic, potential = ra.energy(robot, q, v)
        return kinetic - potential

    # Fourth-order central difference of L(q, v) at fixed v, which equals -dH/dq at fixed p.
    e = 1e-3 * np.eye(robot.n)
    slope = [
        (
            8 * (lagrangian(q + d) - lagrangian(q - d))
            - lagrangian(q + 2 * d)
            + lagrangian(q - 2 * d)
        )
        / 12e-3
        for d in e
    ]
    assert_allclose(force, slope, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"parent": 0}, "parent"),
        ({"joint": 7}, "joint type"),
        ({"axis": (0, 0, 0)}, "zero length"),
        ({"mass": -1.0}, "mass"),
        ({"mass": np.nan}, "mass"),
        ({"rotation": -np.eye(3)}, "rotation"),
        ({"inertia": np.diag([1.0, 1.0, 5.0])}, "triangle"),
        ({"inertia": np.diag([1.0, 1.0, -1.0])}, "positive"),
        ({"com": (0, 0)}, "com"),
    ],
)
def test_bad_links_are_rejected(change, message):
    settings = {"parent": -1, "mass": 1.0, "inertia": np.eye(3), **change}
    with pytest.raises(ValueError, match=message):
        ra.Robot([ra.Link(**settings)])


@both
def test_massless_last_link_is_reported(backend):
    robot = ra.Robot([ra.Link(parent=-1)])
    with pytest.raises(ValueError, match="articulated inertia"):
        ra.acceleration(robot, np.zeros(1), np.zeros(1), backend=backend)


def test_wrong_sizes_and_names_are_rejected(robot):
    with pytest.raises(ValueError, match="shape"):
        ra.mass_matrix(robot, np.zeros(robot.n + 1))
    with pytest.raises(ValueError, match="backend"):
        ra.mass_matrix(robot, np.zeros(robot.n), backend="fortran")
    with pytest.raises(ValueError, match="unknown method"):
        ra.simulate(robot, np.zeros(robot.n), np.zeros(robot.n), 0.01, 1, method="leapfrog")
