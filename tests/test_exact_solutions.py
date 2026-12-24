"""The simulator against systems whose motion is known in closed form."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import ellipj, ellipk

import rigidarm as ra
from rigidarm import analytic
from rigidarm.robots import lagrange_top, point_pendulum, sliding_particle

G = ra.STANDARD_GRAVITY


@pytest.mark.parametrize("amplitude", [0.1, 1.5, 3.0])
def test_pendulum_follows_the_elliptic_function(amplitude):
    length = 0.8
    robot = point_pendulum([length], [2.0])
    period = analytic.pendulum_period(amplitude, length)
    steps = 4000
    path, _ = ra.simulate_passive(robot, [amplitude], [0.0], 2 * period / steps, steps, every=10)
    k = np.sin(amplitude / 2)
    quarter = ellipk(k**2)
    sn = ellipj(quarter + np.sqrt(G / length) * path.t, k**2)[0]
    assert_allclose(path.q[:, 0], 2 * np.arcsin(k * sn), atol=1e-8)


def test_elliptic_integral_against_scipy():
    k = np.array([0.0, 0.3, 0.9, 0.999])
    assert_allclose([analytic.elliptic_k(x) for x in k], ellipk(k**2), rtol=1e-13)


def test_double_pendulum_acceleration_matches_textbook_equations():
    lengths, masses = [0.7, 1.1], [1.3, 0.6]
    robot = point_pendulum(lengths, masses)
    for q, v in np.random.default_rng(0).normal(size=(50, 2, 2)) * 2:
        expected = analytic.double_pendulum_acceleration(q, v, lengths, masses)
        assert_allclose(ra.acceleration(robot, q, v), expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("sign", [-1, 1])
def test_double_pendulum_normal_modes(sign):
    """Equal masses and lengths: omega^2 = (g / l)(2 -+ sqrt 2), absolute angles 1 : -+sqrt 2."""
    length, size = 0.5, 1e-5
    robot = point_pendulum([length] * 2, [1.0] * 2)
    omega = np.sqrt(G / length * (2 + sign * np.sqrt(2)))
    shape = np.array([1.0, -sign * np.sqrt(2) - 1.0])
    path, _ = ra.simulate_passive(robot, size * shape, np.zeros(2), 1e-3, 5000, every=50)
    assert_allclose(path.q / size, np.cos(omega * path.t)[:, None] * shape, atol=1e-6)


def test_lagrange_top_precesses_steadily():
    tilt, spin = 0.5, 120.0
    top = {"mass": 0.3, "distance": 0.05, "transverse": 1.2e-3, "axial": 4e-4}
    precession = analytic.steady_precession(tilt, spin, **top)
    robot = lagrange_top(**top)
    v = [precession, 0.0, spin - precession * np.cos(tilt)]
    path, _ = ra.simulate_passive(robot, [0.0, tilt, 0.0], v, 1e-4, 20000, every=100)
    assert_allclose(path.q[:, 1], tilt, atol=1e-9)
    assert_allclose(path.q[:, 0], precession * path.t, atol=1e-7)


def test_slow_top_has_no_steady_precession():
    with pytest.raises(ValueError, match="spin"):
        analytic.steady_precession(0.5, 1.0, 0.3, 0.05, 1.2e-3, 4e-4)


def test_projectile_is_a_parabola():
    robot = sliding_particle(2.0)
    v = np.array([1.0, -2.0, 5.0])
    path, _ = ra.simulate_passive(robot, np.zeros(3), v, 0.01, 100)
    expected = path.t[:, None] * v
    expected[:, 2] -= 0.5 * G * path.t**2
    assert_allclose(path.q, expected, atol=1e-12)


def _impact(plane, mass, speed, h, steps):
    """Send a particle straight down into the plane, without gravity."""
    robot = sliding_particle(mass, gravity=0.0)
    return ra.simulate(
        robot,
        [0, 0, 0],
        [0, 0, -speed],
        h,
        steps,
        torque=lambda t, q, v: plane.joint_torque(robot, q, v),
    )


def test_elastic_contact_is_half_a_harmonic_oscillation():
    mass, stiffness, speed = 0.5, 1e4, 1.2
    omega = np.sqrt(stiffness / mass)
    steps = 1000
    path = _impact(
        ra.Plane(stiffness=stiffness, dissipation=0.0), mass, speed, np.pi / omega / steps, steps
    )
    assert_allclose(path.q[:, 2], -speed / omega * np.sin(omega * path.t), atol=1e-9)
    assert_allclose(path.v[-1, 2], speed, rtol=1e-6)


@pytest.mark.parametrize("speed", [0.05, 0.5, 2.0])
def test_hunt_crossley_rebound_speed(speed):
    plane = ra.Plane(stiffness=1e4, dissipation=0.6)
    path = _impact(plane, 0.5, speed, 1e-5, 4000)
    assert path.q[-1, 2] > 0
    # The kink at separation limits accuracy to about h * acceleration.
    assert_allclose(path.v[-1, 2], analytic.rebound_speed(speed, 0.6), rtol=1e-4)


def test_sliding_block_stops_at_the_coulomb_distance():
    mass, speed, plane = 1.5, 1.0, ra.Plane(stiffness=1e4, friction=0.3, slip_speed=0.01)
    robot = sliding_particle(mass)
    path = ra.simulate(
        robot,
        [0, 0, -mass * G / plane.stiffness],
        [speed, 0, 0],
        2e-4,
        4000,
        torque=lambda t, q, v: plane.joint_torque(robot, q, v),
    )
    exact = analytic.sliding_distance(speed, plane.friction, plane.slip_speed)
    assert_allclose(path.q[-1, 0], exact, rtol=1e-6)
    assert_allclose(exact, speed**2 / (2 * plane.friction * G), rtol=1e-3)
