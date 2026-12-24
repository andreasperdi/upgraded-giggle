"""Rigid-body algorithms in plain NumPy: the readable reference for the C++ core.

Derivations are in docs/theory.md, sections 3 to 6. Every function takes the
robot first and returns new arrays.
"""

import numpy as np

from .model import REVOLUTE
from .spatial import cross_force, cross_motion, motion_transform, rotation


def joint_placements(robot, q):
    """Rotation and origin of every link frame in its parent frame."""
    placements = []
    for i in range(robot.n):
        R, p = robot.rotation[i], robot.position[i]
        if robot.joint[i] == REVOLUTE:
            placements.append((R @ rotation(robot.axis[i], q[i]), p))
        else:
            placements.append((R, p + R @ (robot.axis[i] * q[i])))
    return placements


def _transforms(robot, q):
    return [motion_transform(R, p) for R, p in joint_placements(robot, q)]


def _base_acceleration(robot):
    """Gravity enters as an upward acceleration of the base."""
    return np.concatenate([np.zeros(3), -robot.gravity])


def rnea(robot, q, v, a):
    """Inverse dynamics by recursive Newton-Euler: tau = M(q) a + b(q, v)."""
    X = _transforms(robot, q)
    velocity, acceleration, force = [], [], []
    for i in range(robot.n):
        parent = robot.parent[i]
        S, I = robot.S[i], robot.spatial_inertia[i]
        v_parent = velocity[parent] if parent >= 0 else np.zeros(6)
        a_parent = acceleration[parent] if parent >= 0 else _base_acceleration(robot)
        vi = X[i] @ v_parent + S * v[i]
        ai = X[i] @ a_parent + S * a[i] + cross_motion(vi) @ S * v[i]
        velocity.append(vi)
        acceleration.append(ai)
        force.append(I @ ai + cross_force(vi) @ (I @ vi))
    tau = np.zeros(robot.n)
    for i in reversed(range(robot.n)):
        tau[i] = robot.S[i] @ force[i]
        if robot.parent[i] >= 0:
            force[robot.parent[i]] = force[robot.parent[i]] + X[i].T @ force[i]
    return tau


def crba(robot, q):
    """Joint-space mass matrix M(q) by the composite-rigid-body algorithm."""
    X = _transforms(robot, q)
    composite = robot.spatial_inertia.copy()
    M = np.zeros((robot.n, robot.n))
    for i in reversed(range(robot.n)):
        if robot.parent[i] >= 0:
            composite[robot.parent[i]] += X[i].T @ composite[i] @ X[i]
        F = composite[i] @ robot.S[i]
        M[i, i] = robot.S[i] @ F
        j = i
        while robot.parent[j] >= 0:
            F = X[j].T @ F
            j = robot.parent[j]
            M[i, j] = M[j, i] = robot.S[j] @ F
    return M


def aba(robot, q, v, tau):
    """Forward dynamics by the articulated-body algorithm, in O(n) operations."""
    X = _transforms(robot, q)
    n = robot.n
    velocity = []
    bias_acceleration = np.zeros((n, 6))
    articulated = robot.spatial_inertia.copy()
    bias_force = np.zeros((n, 6))
    for i in range(n):
        parent = robot.parent[i]
        v_parent = velocity[parent] if parent >= 0 else np.zeros(6)
        vi = X[i] @ v_parent + robot.S[i] * v[i]
        velocity.append(vi)
        bias_acceleration[i] = cross_motion(vi) @ robot.S[i] * v[i]
        bias_force[i] = cross_force(vi) @ (robot.spatial_inertia[i] @ vi)
    U = np.zeros((n, 6))
    D = np.zeros(n)
    u = np.zeros(n)
    for i in reversed(range(n)):
        S = robot.S[i]
        U[i] = articulated[i] @ S
        D[i] = S @ U[i]
        if not D[i] > 0:
            raise ValueError(
                f"joint {i}: articulated inertia is not positive "
                "(massless subtree or non-finite state)"
            )
        u[i] = tau[i] - S @ bias_force[i]
        parent = robot.parent[i]
        if parent >= 0:
            Ia = articulated[i] - np.outer(U[i], U[i]) / D[i]
            pa = bias_force[i] + Ia @ bias_acceleration[i] + U[i] * (u[i] / D[i])
            articulated[parent] += X[i].T @ Ia @ X[i]
            bias_force[parent] += X[i].T @ pa
    acceleration = []
    qdd = np.zeros(n)
    for i in range(n):
        parent = robot.parent[i]
        a_parent = acceleration[parent] if parent >= 0 else _base_acceleration(robot)
        ai = X[i] @ a_parent + bias_acceleration[i]
        qdd[i] = (u[i] - U[i] @ ai) / D[i]
        acceleration.append(ai + robot.S[i] * qdd[i])
    return qdd


def momentum_and_force(robot, q, v):
    """Canonical momentum p = M(q) v and the generalised force -dH/dq.

    With h_i the spatial momentum of the subtree carried by joint i, and w_i the
    weight of that subtree, p_i = S_i . h_i and
    -dH/dq_i = (v_i x S_i) . h_i + S_i . w_i  (docs/theory.md, section 6).
    """
    X = _transforms(robot, q)
    velocity, gravity, h, w = [], [], [], []
    for i in range(robot.n):
        parent = robot.parent[i]
        v_parent = velocity[parent] if parent >= 0 else np.zeros(6)
        g_parent = gravity[parent] if parent >= 0 else -_base_acceleration(robot)
        velocity.append(X[i] @ v_parent + robot.S[i] * v[i])
        gravity.append(X[i] @ g_parent)
        h.append(robot.spatial_inertia[i] @ velocity[i])
        w.append(robot.spatial_inertia[i] @ gravity[i])
    p, force = np.zeros(robot.n), np.zeros(robot.n)
    for i in reversed(range(robot.n)):
        S = robot.S[i]
        p[i] = S @ h[i]
        force[i] = (cross_motion(velocity[i]) @ S) @ h[i] + S @ w[i]
        parent = robot.parent[i]
        if parent >= 0:
            h[parent] = h[parent] + X[i].T @ h[i]
            w[parent] = w[parent] + X[i].T @ w[i]
    return p, force


def energy(robot, q, v):
    """Kinetic and potential energy. Potential is zero when a mass sits at the base origin."""
    kinetic = potential = 0.0
    velocity, frames = [], []
    for i, (R, p) in enumerate(joint_placements(robot, q)):
        parent = robot.parent[i]
        v_parent = velocity[parent] if parent >= 0 else np.zeros(6)
        R0, p0 = frames[parent] if parent >= 0 else (np.eye(3), np.zeros(3))
        velocity.append(motion_transform(R, p) @ v_parent + robot.S[i] * v[i])
        frames.append((R0 @ R, p0 + R0 @ p))
        kinetic += 0.5 * velocity[i] @ robot.spatial_inertia[i] @ velocity[i]
        com = frames[i][1] + frames[i][0] @ robot.com[i]
        potential -= robot.mass[i] * robot.gravity @ com
    return kinetic, potential
