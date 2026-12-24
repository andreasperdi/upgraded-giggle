"""Time-stepping methods for M(q) a + b(q, v) = tau(t, q, v).

``step`` functions share the signature ``(robot, t, q, v, h, torque)`` where
``torque(t, q, v)`` returns every non-gravitational joint force: motors, friction
and contact. See docs/theory.md, sections 5 and 6.
"""

import numpy as np

from .dynamics import acceleration, mass_matrix, momentum_and_force

MIDPOINT_TOLERANCE = 1e-13
MIDPOINT_MAX_ITERATIONS = 100


def euler_step(robot, t, q, v, h, torque):
    """Explicit Euler, first order. Included as a warning, not a recommendation."""
    a = acceleration(robot, q, v, torque(t, q, v))
    return q + h * v, v + h * a


def semi_implicit_step(robot, t, q, v, h, torque):
    """Update velocity first, then position with the new velocity. First order.

    This is the default scheme of many game and robotics engines. It is symplectic
    for a constant mass matrix only, which a robot arm does not have.
    """
    v = v + h * acceleration(robot, q, v, torque(t, q, v))
    return q + h * v, v


def rk4_step(robot, t, q, v, h, torque):
    """Classical fourth-order Runge-Kutta."""

    def rate(time, qs, vs):
        return vs, acceleration(robot, qs, vs, torque(time, qs, vs))

    k1q, k1v = rate(t, q, v)
    k2q, k2v = rate(t + h / 2, q + h / 2 * k1q, v + h / 2 * k1v)
    k3q, k3v = rate(t + h / 2, q + h / 2 * k2q, v + h / 2 * k2v)
    k4q, k4v = rate(t + h, q + h * k3q, v + h * k3v)
    return (
        q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q),
        v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v),
    )


def midpoint_step(robot, t, q, v, h, torque):
    """Implicit midpoint rule on Hamilton's equations. Second order and symplectic.

    Solved by fixed-point iteration on the midpoint velocity. Raises
    ``RuntimeError`` if the step is too large for the iteration to converge.
    """
    p0, _ = momentum_and_force(robot, q, v)
    middle = np.array(v, dtype=float)
    for _ in range(MIDPOINT_MAX_ITERATIONS):
        qm = q + h / 2 * middle
        force = momentum_and_force(robot, qm, middle)[1] + torque(t + h / 2, qm, middle)
        updated = np.linalg.solve(mass_matrix(robot, qm), p0 + h / 2 * force)
        if not np.all(np.isfinite(updated)):
            raise RuntimeError("midpoint iteration diverged")
        change = np.max(np.abs(updated - middle))
        middle = updated
        if change <= MIDPOINT_TOLERANCE * max(1.0, np.max(np.abs(middle))):
            break
    else:
        raise RuntimeError("midpoint iteration did not converge: reduce the time step")
    qm = q + h / 2 * middle
    force = momentum_and_force(robot, qm, middle)[1] + torque(t + h / 2, qm, middle)
    q1 = q + h * middle
    return q1, np.linalg.solve(mass_matrix(robot, q1), p0 + h * force)


STEPPERS = {
    "euler": euler_step,
    "semi_implicit": semi_implicit_step,
    "rk4": rk4_step,
    "midpoint": midpoint_step,
}
