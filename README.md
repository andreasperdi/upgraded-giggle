# rigidarm

[![CI](https://github.com/andreasperdi/upgraded-giggle/actions/workflows/ci.yml/badge.svg)](https://github.com/andreasperdi/upgraded-giggle/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A rigid-body simulator for robot arms, in Python with a C++ core. It is small enough to read in an afternoon, and its accuracy is measured against exact solutions, [MuJoCo](https://mujoco.org) and [Pinocchio](https://github.com/stack-of-tasks/pinocchio).

![A six-axis arm wipes a table. Plots show the contact force and the energy audit.](docs/figures/demo.gif)

*A six-axis arm presses on a table and wipes two circles. Lower plot: the energy stored in the arm (thick blue) matches the work done by the motors and the contact (black) to within 1 µJ.*

## What it does

- **Dynamics** of any tree of revolute and prismatic joints: inverse dynamics (RNEA), mass matrix (CRBA) and O(n) forward dynamics (ABA).
- **Four time steppers**, including an implicit midpoint rule in Hamiltonian form that is symplectic for a robot's changing mass matrix.
- **Contact** of the tool with a plane: Hunt-Crossley normal force and smoothed Coulomb friction.
- **Control**: computed torque, PD with gravity compensation, and inverse kinematics.
- **Two implementations** of the dynamics: readable NumPy and fast C++, tested against each other.

All of the physics is derived in [docs/theory.md](docs/theory.md).

## Install

You need Python 3.10 or newer and a C++17 compiler.

```bash
git clone https://github.com/andreasperdi/upgraded-giggle.git
cd upgraded-giggle
python -m venv .venv && source .venv/bin/activate
pip install ".[analysis,dev]"
pytest
```

To include the comparisons with MuJoCo and Pinocchio, install `".[analysis,dev,crosscheck]"`. Otherwise those tests are skipped.

## Use

```python
import numpy as np
import rigidarm as ra
from rigidarm.robots import six_axis_arm

arm = six_axis_arm(payload=1.0)
q = np.array([0.2, 0.6, 1.1, 0.1, 1.2, 0.3])
hold = (q, np.zeros(6), np.zeros(6))

controller = ra.computed_torque(arm, lambda t: hold, frequency=10.0)
path = ra.simulate(arm, q + 0.1, np.zeros(6), h=1e-3, steps=1000, torque=controller)

print(path.q[-1] - q)           # remaining joint error, rad
print(path.energy(arm)[-1])     # kinetic and potential energy, J
```

## Results

Every number here was produced by the scripts in [`benchmarks/`](benchmarks) and is stored in [`benchmarks/results/`](benchmarks/results) with the machine that ran it.

### Is it correct?

| Check | Largest error |
|---|---|
| Pendulum released at 172°, two periods, against elliptic functions | 1.1 × 10⁻⁹ rad |
| Double pendulum acceleration, 1000 random states, against the textbook equations | 4 × 10⁻¹⁵ relative |
| Rebound speed from a dissipative surface, against the exact implicit equation | 3 × 10⁻⁸ relative |
| Six-axis arm acceleration, 1000 random states, against Pinocchio | 1.3 × 10⁻¹⁴ relative |
| Six-axis arm acceleration, 1000 random states, against MuJoCo | 7 × 10⁻¹³ relative |
| Energy audit of the demo above: stored energy minus work | 7 × 10⁻⁷ J of an 8.4 J range |

The tests also cover the precession of a heavy top, normal modes, sliding friction, the order of accuracy of each stepper, and random branched robots.

### Which time stepper should you use?

![Energy error over 2000 s for four methods](docs/figures/energy_drift.png)

A frictionless double pendulum swings chaotically for 2000 s. Its energy should not change.

- **Semi-implicit Euler loses the energy.** At a 2.5 ms step the error reaches 92% of the available energy. The method is known for good energy behaviour, but that needs a constant mass matrix, which an arm does not have ([explanation](docs/theory.md#5-time-stepping)). It is also MuJoCo's default stepper: for the same model and step, the tests get the same path from both codes.
- **Implicit midpoint keeps the error bounded.** It is 0.4% in the first quarter of the run and 0.4% in the last (10 ms step). RK4's error grows steadily, from 0.3% to 1.0%.
- **RK4 is still the best default.** At 2.5 ms its error is only 1 × 10⁻⁵ after 2000 s, below the midpoint rule's 3 × 10⁻⁴. The midpoint rule wins only for long runs with coarse steps.

![Error against step size and computing time](docs/figures/convergence.png)

The measured orders of accuracy are 1.00, 1.01, 2.00 and 4.01, as theory predicts. For a given computing time, RK4 is the most accurate of the four on this problem.

### Does the C++ core pay for itself?

![Time per forward-dynamics call](docs/figures/speed.png)

Yes. One acceleration of the six-axis arm takes 387 µs in NumPy and 4.4 µs in C++, both called from Python. Inside a compiled loop it takes 2.0 µs. The 2000 s energy runs need millions of evaluations, which would take NumPy many minutes.

From Python, the speed is close to Pinocchio's, but much of each short call is Python overhead. Pinocchio also does far more, including derivatives and code generation, so this is not a claim to match it.

### What does an unknown payload cost a controller?

![Tracking error against payload](docs/figures/payload_error.png)

With a perfect model, computed torque tracks almost exactly while PD control is off by 15 mm. A payload of 0.5 kg that the controller does not know about removes that advantage: 22 mm against 21 mm. Model-based control is only as good as the model.

### Reproduce

```bash
pip install ".[analysis,dev,crosscheck]"
python benchmarks/validation.py
python benchmarks/energy_drift.py
python benchmarks/convergence.py
python benchmarks/speed.py
python benchmarks/payload_error.py
python examples/wipe_table.py      # writes the GIF
```

## Limitations

- **Contact is one point on one flat plane.** There is no collision detection between links or with other objects.
- **Friction creeps.** The smoothed law cannot hold an object perfectly still, and a sharper law needs a smaller step.
- **The base is fixed and each joint has one degree of freedom.** There are no floating bases, ball joints or closed loops.
- **Joints are ideal.** There is no joint friction, motor inertia, torque limit or joint limit.
- **The midpoint solver is simple.** Its fixed-point iteration stops converging when a light link moves fast. The code raises an error instead of returning a wrong result.
- **The arm is generic.** Its dimensions and masses are round numbers, not those of a commercial robot. Nothing here has been compared with a real one.
- **Tested on Linux and macOS.** Windows is untested.

## Layout

| Path | Contents |
|---|---|
| `src/rigidarm/reference.py` | The dynamics algorithms in NumPy. Start here. |
| `cpp/` | The same algorithms and the time steppers in C++17 |
| `src/rigidarm/integrators.py`, `simulate.py` | Time stepping with motors and contact |
| `src/rigidarm/contact.py`, `control.py`, `kinematics.py` | Contact, controllers, inverse kinematics |
| `src/rigidarm/analytic.py` | Exact solutions, independent of the simulator |
| `tests/`, `benchmarks/`, `examples/` | Tests, measurements, demo |

## AI assistance

This project was built with AI assistance. Claude (Anthropic) wrote most of the code, tests and documentation from Andreas's brief, and its commits are marked with a co-author line. The checks above are there so that nobody has to take the code on trust, whoever wrote it.

## Credits

No source code was copied from other projects. The algorithms come from the literature, mainly Featherstone's *Rigid Body Dynamics Algorithms*, and are listed in the [references](docs/theory.md#10-references). The project uses NumPy, SciPy, Matplotlib, Pillow, pybind11 and scikit-build-core, with MuJoCo and Pinocchio for validation only.

## License

[MIT](LICENSE)
