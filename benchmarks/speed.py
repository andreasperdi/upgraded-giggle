"""Forward-dynamics timing: NumPy reference, C++ core, and Pinocchio.

All three are called from Python with the same arrays, so each figure includes one
Python call. The C++ time without that overhead comes from a compiled RK4 rollout.
"""

import timeit

import numpy as np
from common import AQUA, BLUE, ORANGE, plt, save_figure, save_results

import rigidarm as ra
from rigidarm.robots import rod_chain, six_axis_arm

SIZES = [1, 2, 4, 6, 8, 12, 16, 24, 32]


PASSES, SLICE = 25, 0.01


def microseconds(calls):
    """Best time per call for each entry of ``calls``, in microseconds.

    The machine is shared and slows down in bursts. Each pass therefore visits every
    entry for about 10 ms, and the minimum over passes is kept.
    """
    timers = {key: timeit.Timer(call) for key, call in calls.items()}
    numbers = {}
    for key, timer in timers.items():
        numbers[key] = max(1, round(SLICE / (min(timer.repeat(3, 5)) / 5)))
    best = dict.fromkeys(calls, np.inf)
    for _ in range(PASSES):
        for key, timer in timers.items():
            best[key] = min(best[key], timer.timeit(numbers[key]) / numbers[key] * 1e6)
    return best


def pinocchio_model(pin, robot):
    """Serial chains only, which is all this script needs."""
    model = pin.Model()
    model.gravity.linear = robot.gravity
    for i in range(robot.n):
        joint = model.addJoint(
            i,
            pin.JointModelRevoluteUnaligned(robot.axis[i]),
            pin.SE3(robot.rotation[i], robot.position[i]),
            f"joint{i}",
        )
        inertia = pin.Inertia(float(robot.mass[i]), robot.com[i], robot.inertia[i])
        model.appendBodyToJoint(joint, inertia, pin.SE3.Identity())
    return model, model.createData()


EVALUATIONS = 400


def calls_for(robot, state):
    """The same acceleration by each route. ``rollout`` runs EVALUATIONS of them in C++."""
    zero = np.zeros(robot.n)
    return {
        "python": lambda: ra.acceleration(robot, *state, backend="python"),
        "cpp": lambda: ra.acceleration(robot, *state),
        "rollout": lambda: ra.simulate_passive(
            robot, zero + 0.1, zero, 1e-5, EVALUATIONS // 4, "rk4", every=EVALUATIONS
        ),
    }


def main():
    import pinocchio as pin

    rng = np.random.default_rng(0)
    calls = {}
    for n in SIZES:
        robot = rod_chain(n)
        state = rng.normal(size=(3, n))
        model, data = pinocchio_model(pin, robot)
        assert np.allclose(ra.acceleration(robot, *state), pin.aba(model, data, *state))
        for name, call in calls_for(robot, state).items():
            calls[name, n] = call
        calls["pinocchio", n] = lambda m=model, d=data, s=state: pin.aba(m, d, *s)
    for name, call in calls_for(six_axis_arm(), rng.normal(size=(3, 6))).items():
        calls[name, "arm"] = call

    best = microseconds(calls)
    for key in best:
        if key[0] == "rollout":
            best[key] /= EVALUATIONS
    table = {name: [best[name, n] for n in SIZES] for name in ("python", "cpp", "pinocchio")}
    table["cpp_without_python_call"] = [best["rollout", n] for n in SIZES]
    arm_result = {
        "python_us": best["python", "arm"],
        "cpp_us": best["cpp", "arm"],
        "cpp_without_python_call_us": best["rollout", "arm"],
    }

    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    series = [
        ("python", "NumPy reference", ORANGE),
        ("pinocchio", "Pinocchio", AQUA),
        ("cpp", "C++ core", BLUE),
    ]
    for key, label, color in series:
        axis.loglog(SIZES, table[key], "o-", color=color, label=label, markersize=5)
    axis.set(
        title="One forward-dynamics call from Python",
        xlabel="Number of joints",
        ylabel="Time (µs)",
    )
    axis.set_xticks(SIZES, [str(n) for n in SIZES])
    axis.minorticks_off()
    axis.legend(fontsize=9)
    save_figure(figure, "speed")
    save_results(
        "speed",
        {
            "pinocchio_version": pin.__version__,
            "joints": SIZES,
            "time_us": table,
            "arm": arm_result,
        },
    )


if __name__ == "__main__":
    main()
