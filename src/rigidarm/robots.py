"""Ready-made models: textbook systems with exact solutions, and a six-axis arm."""

import numpy as np

from .model import PRISMATIC, REVOLUTE, STANDARD_GRAVITY, Link, Robot

Y = (0.0, 1.0, 0.0)


def point_pendulum(lengths, masses, gravity=STANDARD_GRAVITY):
    """Planar chain of point masses on massless rods. All angles zero = hanging down."""
    links = []
    for i, (length, mass) in enumerate(zip(lengths, masses, strict=True)):
        offset = (0.0, 0.0, 0.0) if i == 0 else (0.0, 0.0, -lengths[i - 1])
        links.append(
            Link(parent=i - 1, axis=Y, position=offset, mass=mass, com=(0.0, 0.0, -length))
        )
    return Robot(links, gravity=(0, 0, -gravity), tool=(0, 0, -lengths[-1]))


def rod_inertia(mass, length, radius):
    """Solid cylinder along z, about its centre of mass."""
    transverse = mass * (3 * radius**2 + length**2) / 12
    return np.diag([transverse, transverse, mass * radius**2 / 2])


def rod_chain(n, length=0.3, mass=1.0, radius=0.03):
    """Three-dimensional chain of ``n`` rods whose joint axes alternate between y and x."""
    links = []
    for i in range(n):
        links.append(
            Link(
                parent=i - 1,
                axis=Y if i % 2 == 0 else (1.0, 0.0, 0.0),
                position=(0, 0, 0) if i == 0 else (0, 0, -length),
                mass=mass,
                com=(0, 0, -length / 2),
                inertia=rod_inertia(mass, length, radius),
            )
        )
    return Robot(links, tool=(0, 0, -length))


def lagrange_top(mass, distance, transverse, axial, gravity=STANDARD_GRAVITY):
    """Heavy symmetric top on a fixed point, with z-x-z Euler angles as joints.

    ``transverse`` is the moment about the fixed point, ``axial`` the one about
    the symmetry axis. The first two links carry the angles and have no mass.
    """
    about_com = transverse - mass * distance**2
    return Robot(
        [
            Link(parent=-1, axis=(0, 0, 1)),
            Link(parent=0, axis=(1, 0, 0)),
            Link(
                parent=1,
                axis=(0, 0, 1),
                mass=mass,
                com=(0, 0, distance),
                inertia=np.diag([about_com, about_com, axial]),
            ),
        ],
        gravity=(0, 0, -gravity),
    )


def sliding_particle(mass, gravity=STANDARD_GRAVITY):
    """A particle on three prismatic joints: free flight, and contact with a plane."""
    return Robot(
        [
            Link(parent=-1, joint=PRISMATIC, axis=(1, 0, 0)),
            Link(parent=0, joint=PRISMATIC, axis=(0, 1, 0)),
            Link(parent=1, joint=PRISMATIC, axis=(0, 0, 1), mass=mass),
        ],
        gravity=(0, 0, -gravity),
    )


def six_axis_arm(payload=0.0):
    """Generic industrial-style arm, 0.85 m reach plus wrist.

    The dimensions and masses are round numbers chosen for this project. They do
    not describe a commercial robot. Links are solid cylinders. ``payload`` adds
    a point mass at the tool.
    """
    segments = [
        # axis,      offset from parent, length along z, mass, radius
        ((0, 0, 1), (0.0, 0.0, 0.00), 0.30, 6.0, 0.070),
        ((0, 1, 0), (0.0, 0.0, 0.30), 0.45, 8.0, 0.060),
        ((0, 1, 0), (0.0, 0.0, 0.45), 0.40, 4.0, 0.050),
        ((0, 0, 1), (0.0, 0.0, 0.40), 0.10, 1.5, 0.045),
        ((0, 1, 0), (0.0, 0.0, 0.10), 0.10, 1.2, 0.045),
        ((0, 0, 1), (0.0, 0.0, 0.10), 0.10, 0.6, 0.040),
    ]
    links = []
    for i, (axis, offset, length, mass, radius) in enumerate(segments):
        com = np.array([0.0, 0.0, length / 2])
        inertia = rod_inertia(mass, length, radius)
        total = mass
        if i == len(segments) - 1 and payload > 0:
            tip = np.array([0.0, 0.0, length])
            total = mass + payload
            combined = (mass * com + payload * tip) / total
            for m, point in ((mass, com), (payload, tip)):
                d = point - combined
                inertia = inertia + m * (d @ d * np.eye(3) - np.outer(d, d))
            com = combined
        links.append(
            Link(
                parent=i - 1,
                joint=REVOLUTE,
                axis=axis,
                position=offset,
                mass=total,
                com=tuple(com),
                inertia=inertia,
            )
        )
    return Robot(links, tool=(0, 0, segments[-1][2]))
