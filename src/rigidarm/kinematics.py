"""Positions, Jacobians and inverse kinematics of the tool point."""

import numpy as np

from .model import REVOLUTE
from .reference import joint_placements


def link_frames(robot, q):
    """World rotation and origin of every link frame."""
    frames = []
    for i, (R, p) in enumerate(joint_placements(robot, q)):
        parent = robot.parent[i]
        if parent >= 0:
            R0, p0 = frames[parent]
            R, p = R0 @ R, p0 + R0 @ p
        frames.append((R, p))
    return frames


def tool_pose(robot, q):
    """World rotation of the last link and world position of the tool point."""
    R, p = link_frames(robot, q)[-1]
    return R, p + R @ robot.tool


def tool_jacobian(robot, q):
    """Return ``(point, J)`` with J of shape (6, n) mapping rates to [omega, velocity]."""
    frames = link_frames(robot, q)
    R, p = frames[-1]
    point = p + R @ robot.tool
    J = np.zeros((6, robot.n))
    i = robot.n - 1
    while i >= 0:
        R, p = frames[i]
        axis = R @ robot.axis[i]
        if robot.joint[i] == REVOLUTE:
            J[:3, i] = axis
            J[3:, i] = np.cross(axis, point - p)
        else:
            J[3:, i] = axis
        i = robot.parent[i]
    return point, J


def rotation_error(R, target):
    """Rotation vector that carries ``R`` to ``target``, in world coordinates."""
    E = target @ R.T
    axial = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    sine = np.linalg.norm(axial)
    cosine = 0.5 * (np.trace(E) - 1.0)
    if sine > 1e-9:
        return axial * (np.arctan2(sine, cosine) / sine)
    if cosine > 0:
        return axial
    # Half turn: the axis is the column of E + 1 with the largest diagonal entry.
    B = 0.5 * (E + np.eye(3))
    k = int(np.argmax(np.diag(B)))
    return np.pi * B[:, k] / np.linalg.norm(B[:, k])


def inverse_kinematics(robot, position, rotation, guess, damping=1e-3, tol=1e-10, max_iter=200):
    """Joint angles that reach a tool pose, by damped least squares.

    Raises ``RuntimeError`` when the pose is not reached from ``guess``.
    """
    q = np.array(guess, dtype=float)
    for _ in range(max_iter):
        R, _ = tool_pose(robot, q)
        point, J = tool_jacobian(robot, q)
        error = np.concatenate([rotation_error(R, rotation), position - point])
        size = np.linalg.norm(error)
        if size < tol:
            return q
        # Damping shrinks with the error, so convergence near the solution stays fast.
        weight = damping * min(1.0, size)
        q += J.T @ np.linalg.solve(J @ J.T + weight * np.eye(6), error)
    raise RuntimeError(f"inverse kinematics stopped with error {size:.2e}")
