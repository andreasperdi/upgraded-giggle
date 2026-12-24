import numpy as np
import pytest

from rigidarm import PRISMATIC, Link, Robot
from rigidarm.robots import rod_chain, six_axis_arm


def random_tree(seed, n=7):
    """Branched robot with random geometry, mixed joints and generic inertias."""
    rng = np.random.default_rng(seed)
    links = []
    for i in range(n):
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        Q *= np.sign(np.linalg.det(Q))
        B = rng.normal(size=(3, 3))
        second_moment = B @ B.T * 0.02
        links.append(
            Link(
                parent=int(rng.integers(-1, i)) if i else -1,
                joint=PRISMATIC if i % 3 == 2 else 0,
                axis=rng.normal(size=3),
                position=rng.normal(size=3) * 0.3,
                rotation=Q,
                mass=rng.uniform(0.5, 3.0),
                com=rng.normal(size=3) * 0.1,
                inertia=np.trace(second_moment) * np.eye(3) - second_moment,
            )
        )
    return Robot(links, gravity=rng.normal(size=3) * 5)


ROBOTS = {
    "arm": lambda: six_axis_arm(payload=1.5),
    "chain": lambda: rod_chain(5),
    "tree-1": lambda: random_tree(1),
    "tree-2": lambda: random_tree(2),
}


@pytest.fixture(params=sorted(ROBOTS))
def robot(request):
    return ROBOTS[request.param]()


@pytest.fixture
def state(robot):
    """Random position, velocity and torque for the current robot."""
    return np.random.default_rng(42).normal(size=(3, robot.n))
