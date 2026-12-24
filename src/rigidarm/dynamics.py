"""Public dynamics functions. Each runs in C++ unless ``backend="python"`` is given.

The two implementations are tested against each other and against MuJoCo and
Pinocchio. The Python one exists to be read; the C++ one exists to be fast.
"""

import numpy as np

from . import _core, reference
from .reference import energy

__all__ = [
    "acceleration",
    "compiled",
    "energy",
    "inverse_dynamics",
    "mass_matrix",
    "momentum_and_force",
]


def compiled(robot):
    """Return the C++ counterpart of ``robot``, built once and cached on it."""
    core = getattr(robot, "_compiled", None)
    if core is None:
        core = _core.Dynamics(
            robot.parent,
            robot.joint,
            robot.axis,
            robot.position,
            robot.rotation,
            robot.S,
            robot.spatial_inertia,
            robot.gravity,
        )
        robot._compiled = core
    return core


def _use_python(backend):
    if backend not in ("cpp", "python"):
        raise ValueError(f"backend must be 'cpp' or 'python', got {backend!r}")
    return backend == "python"


def inverse_dynamics(robot, q, v, a, backend="cpp"):
    """Joint torques that produce acceleration ``a`` (RNEA)."""
    if _use_python(backend):
        return reference.rnea(robot, q, v, a)
    return compiled(robot).rnea(q, v, a)


def mass_matrix(robot, q, backend="cpp"):
    """Joint-space mass matrix M(q) (CRBA)."""
    if _use_python(backend):
        return reference.crba(robot, q)
    return compiled(robot).crba(q)


def acceleration(robot, q, v, tau=None, backend="cpp"):
    """Joint accelerations caused by torques ``tau``, zero by default (ABA)."""
    tau = np.zeros(robot.n) if tau is None else tau
    if _use_python(backend):
        return reference.aba(robot, q, v, tau)
    return compiled(robot).aba(q, v, tau)


def momentum_and_force(robot, q, v, backend="cpp"):
    """Canonical momentum M(q) v and generalised force -dH/dq."""
    if _use_python(backend):
        return reference.momentum_and_force(robot, q, v)
    return compiled(robot).momentum_and_force(q, v)
