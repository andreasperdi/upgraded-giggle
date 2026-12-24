"""Robot description: a tree of rigid links joined by one-degree-of-freedom joints."""

from dataclasses import dataclass, field

import numpy as np

from .spatial import spatial_inertia

REVOLUTE = 0
PRISMATIC = 1
STANDARD_GRAVITY = 9.80665


@dataclass(frozen=True)
class Link:
    """One moving link and the joint that attaches it to its parent.

    The link frame coincides with the joint frame. ``position`` and ``rotation``
    place that frame in the parent link when the joint coordinate is zero.
    ``com`` and ``inertia`` (about the centre of mass) use link coordinates.
    """

    parent: int
    joint: int = REVOLUTE
    axis: tuple = (0.0, 0.0, 1.0)
    position: tuple = (0.0, 0.0, 0.0)
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    mass: float = 0.0
    com: tuple = (0.0, 0.0, 0.0)
    inertia: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))


class Robot:
    """Validated, array-based robot model used by every algorithm.

    ``tool`` is a point fixed in the last link; contact and Cartesian control use it.
    ``ABA``, ``RNEA`` and ``CRBA`` rely on parents being listed before children.
    """

    def __init__(self, links, gravity=(0.0, 0.0, -STANDARD_GRAVITY), tool=(0.0, 0.0, 0.0)):
        if not links:
            raise ValueError("a robot needs at least one link")
        self.links = tuple(links)
        self.n = len(self.links)
        self.gravity = _vector(gravity, "gravity")
        self.tool = _vector(tool, "tool")
        self.parent = np.array([link.parent for link in links], dtype=np.int32)
        self.joint = np.array([link.joint for link in links], dtype=np.int32)
        self.axis = np.zeros((self.n, 3))
        self.position = np.zeros((self.n, 3))
        self.rotation = np.zeros((self.n, 3, 3))
        self.mass = np.zeros(self.n)
        self.com = np.zeros((self.n, 3))
        self.inertia = np.zeros((self.n, 3, 3))
        for i, link in enumerate(links):
            self._load(i, link)
        # Motion subspace S_i: the spatial velocity produced by a unit joint rate.
        self.S = np.zeros((self.n, 6))
        for i in range(self.n):
            start = 0 if self.joint[i] == REVOLUTE else 3
            self.S[i, start : start + 3] = self.axis[i]
        self.spatial_inertia = np.array(
            [
                spatial_inertia(m, c, I)
                for m, c, I in zip(self.mass, self.com, self.inertia, strict=True)
            ]
        )

    def _load(self, i, link):
        name = f"link {i}"
        if not -1 <= link.parent < i:
            raise ValueError(f"{name}: parent must be -1 or an earlier link, got {link.parent}")
        if link.joint not in (REVOLUTE, PRISMATIC):
            raise ValueError(f"{name}: unknown joint type {link.joint}")
        axis = _vector(link.axis, f"{name} axis")
        length = np.linalg.norm(axis)
        if length < 1e-12:
            raise ValueError(f"{name}: joint axis has zero length")
        R = _matrix(link.rotation, f"{name} rotation")
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-9) or np.linalg.det(R) < 0:
            raise ValueError(f"{name}: rotation is not a proper rotation matrix")
        I = _matrix(link.inertia, f"{name} inertia")
        if not np.isfinite(link.mass) or link.mass < 0:
            raise ValueError(f"{name}: mass must be finite and non-negative")
        if not np.allclose(I, I.T, atol=1e-12) or np.linalg.eigvalsh(I)[0] < -1e-12:
            raise ValueError(f"{name}: inertia must be symmetric and positive semidefinite")
        moments = np.linalg.eigvalsh(I)
        if moments[0] + moments[1] < moments[2] * (1 - 1e-9) - 1e-12:
            raise ValueError(f"{name}: principal moments break the triangle inequality")
        self.axis[i] = axis / length
        self.position[i] = _vector(link.position, f"{name} position")
        self.rotation[i] = R
        self.mass[i] = link.mass
        self.com[i] = _vector(link.com, f"{name} com")
        self.inertia[i] = I


def _vector(value, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be three finite numbers")
    return array


def _matrix(value, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (3, 3) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 3x3 matrix")
    return array
