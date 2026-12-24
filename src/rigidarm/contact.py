"""Compliant contact between the tool point and a horizontal plane.

Normal force: Hunt and Crossley (1975), ``N = k d (1 + c * d_rate)``, never negative.
Friction: Coulomb, smoothed below ``slip_speed``. See docs/theory.md, section 7.
"""

from dataclasses import dataclass

import numpy as np

from .kinematics import tool_jacobian


@dataclass(frozen=True)
class Plane:
    """Horizontal surface at ``height``.

    ``stiffness`` is in N/m, ``dissipation`` in s/m, ``friction`` is the Coulomb
    coefficient, and ``slip_speed`` (m/s) sets the width of the friction smoothing.
    A smaller ``slip_speed`` is closer to Coulomb's law but stiffer: explicit methods
    need a step below roughly ``slip_speed * mass / (friction * normal)``.
    """

    height: float = 0.0
    stiffness: float = 2e4
    dissipation: float = 0.5
    friction: float = 0.4
    slip_speed: float = 1e-2

    def force(self, point, velocity):
        """World-frame force on a tool at ``point`` moving with ``velocity``."""
        depth = self.height - point[2]
        if depth <= 0:
            return np.zeros(3)
        normal = max(0.0, self.stiffness * depth * (1.0 - self.dissipation * velocity[2]))
        slip = np.array([velocity[0], velocity[1], 0.0])
        speed = np.hypot(velocity[0], velocity[1])
        force = -self.friction * normal * slip / np.hypot(speed, self.slip_speed)
        force[2] = normal
        return force

    def joint_torque(self, robot, q, v):
        """The same force expressed as joint torques, J^T f."""
        point, J = tool_jacobian(robot, q)
        linear = J[3:]
        return linear.T @ self.force(point, linear @ v)
