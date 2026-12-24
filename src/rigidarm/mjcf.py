"""Export a robot to MuJoCo's XML format, so other people's tools can check ours."""

import numpy as np

from .model import REVOLUTE


def _text(values):
    return " ".join(repr(float(x)) for x in np.ravel(values))


def to_mjcf(robot, integrator="RK4", timestep=1e-3):
    """Return an MJCF string with the same frames, inertias, gravity and joint order."""
    children = {i: [] for i in range(-1, robot.n)}
    for i, parent in enumerate(robot.parent):
        children[int(parent)].append(i)

    def body(i):
        R, I = robot.rotation[i], robot.inertia[i]
        kind = "hinge" if robot.joint[i] == REVOLUTE else "slide"
        inertial = ""
        if robot.mass[i] > 0:
            full = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
            inertial = (
                f'<inertial pos="{_text(robot.com[i])}" mass="{_text(robot.mass[i])}" '
                f'fullinertia="{_text(full)}"/>'
            )
        inner = "".join(body(child) for child in children[i])
        return (
            f'<body name="link{i}" pos="{_text(robot.position[i])}" '
            f'xyaxes="{_text(np.concatenate([R[:, 0], R[:, 1]]))}">'
            f'{inertial}<joint name="joint{i}" type="{kind}" axis="{_text(robot.axis[i])}"/>'
            f"{inner}</body>"
        )

    bodies = "".join(body(i) for i in children[-1])
    return (
        f'<mujoco><compiler angle="radian" autolimits="true"/>'
        f'<option gravity="{_text(robot.gravity)}" integrator="{integrator}" '
        f'timestep="{timestep!r}"/><worldbody>{bodies}</worldbody></mujoco>'
    )
