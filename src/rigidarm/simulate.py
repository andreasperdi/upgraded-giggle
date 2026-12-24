"""Run a simulation and return its trajectory."""

from dataclasses import dataclass

import numpy as np

from .dynamics import compiled, energy
from .integrators import STEPPERS


@dataclass(frozen=True)
class Trajectory:
    """Sampled states. Row ``k`` of ``q`` and ``v`` is the state at ``t[k]``."""

    t: np.ndarray
    q: np.ndarray
    v: np.ndarray

    def energy(self, robot):
        """Array of shape (samples, 2): kinetic and potential energy."""
        return np.array([energy(robot, q, v) for q, v in zip(self.q, self.v, strict=True)])


def _checked(robot, q, v, h, steps, every):
    q, v = np.array(q, dtype=float), np.array(v, dtype=float)
    if q.shape != (robot.n,) or v.shape != (robot.n,):
        raise ValueError(f"q and v must have {robot.n} entries")
    if not h > 0 or steps < 0 or every < 1:
        raise ValueError("need h > 0, steps >= 0 and every >= 1")
    return q, v


def simulate(robot, q, v, h, steps, method="rk4", torque=None, every=1):
    """Integrate with a torque callback ``torque(t, q, v)``. Zero torque by default."""
    q, v = _checked(robot, q, v, h, steps, every)
    if method not in STEPPERS:
        raise ValueError(f"unknown method {method!r}, choose from {sorted(STEPPERS)}")
    step = STEPPERS[method]
    zero = np.zeros(robot.n)
    torque = torque or (lambda t, q, v: zero)
    times, qs, vs = [0.0], [q], [v]
    for k in range(steps):
        q, v = step(robot, k * h, q, v, h, torque)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(v))):
            raise RuntimeError("the state diverged: reduce the time step")
        if (k + 1) % every == 0:
            times.append((k + 1) * h)
            qs.append(q)
            vs.append(v)
    return Trajectory(np.array(times), np.array(qs), np.array(vs))


def simulate_passive(robot, q, v, h, steps, method="rk4", tau=None, every=1):
    """Integrate in C++ under a constant torque. Returns ``(trajectory, evaluations)``."""
    q, v = _checked(robot, q, v, h, steps, every)
    tau = np.zeros(robot.n) if tau is None else np.asarray(tau, dtype=float)
    record, evaluations = compiled(robot).rollout(method, q, v, tau, h, steps, every)
    times = h * every * np.arange(len(record))
    return Trajectory(times, record[:, : robot.n], record[:, robot.n :]), evaluations
