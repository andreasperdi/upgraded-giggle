"""Exact solutions used to validate the simulator. None of them call the simulator."""

import numpy as np

from .model import STANDARD_GRAVITY


def elliptic_k(modulus):
    """Complete elliptic integral of the first kind K(k), by the AGM."""
    a, b = 1.0, np.sqrt(1.0 - modulus**2)
    while abs(a - b) > 1e-15 * a:
        a, b = 0.5 * (a + b), np.sqrt(a * b)
    return np.pi / (2 * a)


def pendulum_period(amplitude, length, gravity=STANDARD_GRAVITY):
    """Period of a point pendulum released from rest at ``amplitude``."""
    return 4 * np.sqrt(length / gravity) * elliptic_k(np.sin(amplitude / 2))


def double_pendulum_acceleration(q, v, lengths, masses, gravity=STANDARD_GRAVITY):
    """Textbook double pendulum. ``q[1]`` is the angle relative to the first rod."""
    l1, l2 = lengths
    m1, m2 = masses
    a1, a2 = q[0], q[0] + q[1]
    w1, w2 = v[0], v[0] + v[1]
    d = a1 - a2
    mass = np.array(
        [[(m1 + m2) * l1, m2 * l2 * np.cos(d)], [l1 * np.cos(d), l2]],
    )
    rhs = np.array(
        [
            -m2 * l2 * w2**2 * np.sin(d) - (m1 + m2) * gravity * np.sin(a1),
            l1 * w1**2 * np.sin(d) - gravity * np.sin(a2),
        ]
    )
    absolute = np.linalg.solve(mass, rhs)
    return np.array([absolute[0], absolute[1] - absolute[0]])


def steady_precession(tilt, spin, mass, distance, transverse, axial, gravity=STANDARD_GRAVITY):
    """Slow precession rate of a heavy symmetric top held at constant ``tilt``.

    ``spin`` is the conserved angular velocity component along the symmetry axis.
    Raises ``ValueError`` when the top spins too slowly to precess steadily.
    """
    c = np.cos(tilt)
    b = axial * spin
    discriminant = b**2 - 4 * transverse * c * mass * gravity * distance
    if discriminant < 0:
        raise ValueError("no steady precession: the spin is too low")
    return 2 * mass * gravity * distance / (b + np.sqrt(discriminant))


def rebound_speed(impact_speed, dissipation, tol=1e-14):
    """Rebound speed of a mass hitting a Hunt-Crossley surface without gravity.

    Solves G(v_in) = G(-v_out), with G(v) = v/c - ln(1 + c v)/c^2, by bisection.
    """
    c = dissipation
    if c == 0:
        return impact_speed

    def G(v):
        return v / c - np.log1p(c * v) / c**2

    low, high = 0.0, min(impact_speed, (1 - 1e-15) / c)
    target = G(impact_speed)
    while high - low > tol * impact_speed:
        middle = 0.5 * (low + high)
        low, high = (middle, high) if G(-middle) < target else (low, middle)
    return 0.5 * (low + high)


def sliding_distance(speed, friction, slip_speed, gravity=STANDARD_GRAVITY):
    """Distance a block slides before stopping under the smoothed friction law.

    Integral of sqrt(v^2 + s^2) dv / (mu g). It tends to v^2 / (2 mu g) as s -> 0.
    """
    v, s = speed, slip_speed
    root = np.hypot(v, s)
    return 0.5 * (v * root + s**2 * np.arcsinh(v / s)) / (friction * gravity)
