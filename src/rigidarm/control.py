"""Trajectory-tracking controllers. Each returns ``torque(t, q, v)``.

``reference(t)`` must return desired ``(q, v, a)``.
"""

import numpy as np

from .dynamics import inverse_dynamics


def pd_gravity(model, reference, kp, kd):
    """PD feedback plus gravity compensation: the common industrial baseline."""
    zero = np.zeros(model.n)

    def torque(t, q, v):
        qd, vd, _ = reference(t)
        return kp * (qd - q) + kd * (vd - v) + inverse_dynamics(model, q, zero, zero)

    return torque


def computed_torque(model, reference, frequency):
    """Feedback linearisation with critically damped error at ``frequency`` rad/s.

    ``model`` is what the controller believes. Passing a robot that differs from the
    simulated one shows how the method degrades with model error.
    """

    def torque(t, q, v):
        qd, vd, ad = reference(t)
        command = ad + frequency**2 * (qd - q) + 2 * frequency * (vd - v)
        return inverse_dynamics(model, q, v, command)

    return torque
