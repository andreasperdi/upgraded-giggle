"""Spatial (6D) vector algebra, following Featherstone's conventions.

A motion vector is ``[angular, linear]`` and a force vector is ``[moment, force]``.
Both are written in the coordinates of a link frame, about that frame's origin.
See docs/theory.md, section 2.
"""

import numpy as np


def skew(a):
    """Return the 3x3 matrix with ``skew(a) @ b == np.cross(a, b)``."""
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def rotation(axis, angle):
    """Rodrigues' formula: rotation by ``angle`` about the unit vector ``axis``."""
    K = skew(axis)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def motion_transform(R, p):
    """Return X mapping parent-frame motion vectors to child coordinates.

    ``R`` holds the child axes as columns in parent coordinates and ``p`` is the
    child origin in the parent frame. ``X.T`` maps child forces to the parent.
    """
    E = R.T
    X = np.zeros((6, 6))
    X[:3, :3] = E
    X[3:, 3:] = E
    X[3:, :3] = -E @ skew(p)
    return X


def cross_motion(v):
    """Matrix of the spatial cross product ``v x m`` acting on motion vectors."""
    X = np.zeros((6, 6))
    X[:3, :3] = X[3:, 3:] = skew(v[:3])
    X[3:, :3] = skew(v[3:])
    return X


def cross_force(v):
    """Matrix of the spatial cross product ``v x* f`` acting on force vectors."""
    return -cross_motion(v).T


def spatial_inertia(mass, com, inertia_com):
    """6x6 inertia about the frame origin (parallel-axis theorem in matrix form)."""
    C = skew(com)
    I = np.zeros((6, 6))
    I[:3, :3] = inertia_com + mass * (C @ C.T)
    I[:3, 3:] = mass * C
    I[3:, :3] = mass * C.T
    I[3:, 3:] = mass * np.eye(3)
    return I
