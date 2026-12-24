"""Agreement with two independent codes: MuJoCo and Pinocchio.

Skipped when those packages are missing. Continuous integration installs both.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import rigidarm as ra
from rigidarm.mjcf import to_mjcf


def to_pinocchio(pin, robot):
    """Return ``(model, data, order)`` where ``order[k]`` is our index of its joint ``k``.

    Pinocchio's CRBA silently drops terms unless joints are added depth-first, so
    the joints are renumbered here.
    """
    order = []

    def visit(i):
        order.append(i)
        for child in np.flatnonzero(robot.parent == i):
            visit(int(child))

    for root in np.flatnonzero(robot.parent == -1):
        visit(int(root))
    model = pin.Model()
    model.gravity.linear = robot.gravity
    joint_id = {-1: 0}
    for i in order:
        kind = (
            pin.JointModelRevoluteUnaligned
            if robot.joint[i] == ra.REVOLUTE
            else pin.JointModelPrismaticUnaligned
        )
        placement = pin.SE3(robot.rotation[i], robot.position[i])
        joint = joint_id[i] = model.addJoint(
            joint_id[int(robot.parent[i])], kind(robot.axis[i]), placement, f"j{i}"
        )
        inertia = pin.Inertia(float(robot.mass[i]), robot.com[i], robot.inertia[i])
        model.appendBodyToJoint(joint, inertia, pin.SE3.Identity())
    return model, model.createData(), np.array(order)


def test_pinocchio_agrees(robot, state):
    pin = pytest.importorskip("pinocchio")
    model, data, order = to_pinocchio(pin, robot)
    q, v, x = state
    args = q[order], v[order], x[order]
    tau = pin.rnea(model, data, *args)
    assert_allclose(ra.inverse_dynamics(robot, q, v, x)[order], tau, atol=1e-10)
    qdd = pin.aba(model, data, *args)
    assert_allclose(ra.acceleration(robot, q, v, x)[order], qdd, rtol=1e-9, atol=1e-9)
    M = ra.mass_matrix(robot, q)[np.ix_(order, order)]
    assert_allclose(np.triu(M), np.triu(pin.crba(model, data, args[0])), atol=1e-11)


@pytest.fixture
def mujoco_pair(robot):
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(to_mjcf(robot))
    data = mujoco.MjData(model)
    # MuJoCo numbers joints depth-first, so map ours through the exported names.
    order = np.array([model.joint(f"joint{i}").dofadr[0] for i in range(robot.n)])
    return mujoco, model, data, order


def test_mujoco_acceleration_agrees(robot, state, mujoco_pair):
    mujoco, model, data, order = mujoco_pair
    q, v, tau = state
    data.qpos[order], data.qvel[order], data.qfrc_applied[order] = q, v, tau
    mujoco.mj_forward(model, data)
    assert_allclose(ra.acceleration(robot, q, v, tau), data.qacc[order], rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize(("method", "theirs"), [("rk4", "RK4"), ("semi_implicit", "Euler")])
def test_mujoco_trajectory_agrees(robot, state, mujoco_pair, method, theirs):
    """Same method and step: the paths should differ by round-off only.

    MuJoCo's "Euler" is the semi-implicit scheme, and it is MuJoCo's default.
    """
    mujoco, model, data, order = mujoco_pair
    assert mujoco.MjOption().integrator == mujoco.mjtIntegrator.mjINT_EULER
    model.opt.integrator = getattr(mujoco.mjtIntegrator, f"mjINT_{theirs.upper()}")
    q, v = state[0], 0.3 * state[1]
    data.qpos[order], data.qvel[order] = q, v
    for _ in range(200):
        mujoco.mj_step(model, data)
    path, _ = ra.simulate_passive(robot, q, v, 1e-3, 200, method, every=200)
    assert_allclose(path.q[-1], data.qpos[order], atol=1e-8)
