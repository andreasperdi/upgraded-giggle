"""Accuracy against step size, and against computing time.

System: three-link spatial chain released from rest, compared after 1 s with an RK4
run whose step is ten times smaller than the finest one shown.
"""

import time

import numpy as np
from common import INK, METHOD_STYLE, MUTED, plt, save_figure, save_results

import rigidarm as ra
from rigidarm.robots import rod_chain

ROBOT, START, DURATION = rod_chain(3), np.array([1.2, 0.8, 0.5]), 1.0
STEPS = [50, 100, 200, 400, 800, 1600, 3200]
REPEATS = 7


def run(method, steps):
    path, _ = ra.simulate_passive(
        ROBOT, START, np.zeros(3), DURATION / steps, steps, method, every=steps
    )
    return path.q[-1]


def best_time(method, steps):
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        run(method, steps)
        times.append(time.perf_counter() - start)
    return min(times)


def main():
    exact = run("rk4", STEPS[-1] * 10)
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    results = {}
    h = DURATION / np.array(STEPS)
    for method, (label, color) in METHOD_STYLE.items():
        error = np.array([np.linalg.norm(run(method, n) - exact) for n in STEPS])
        cost = np.array([best_time(method, n) for n in STEPS])
        order = np.polyfit(np.log(h[-3:]), np.log(error[-3:]), 1)[0]
        left.loglog(h * 1000, error, "o-", color=color, label=label, markersize=5)
        right.loglog(cost * 1000, error, "o-", color=color, markersize=5)
        results[method] = {
            "step_s": h.tolist(),
            "error_rad": error.tolist(),
            "time_s": cost.tolist(),
            "observed_order": order,
        }
    for order, anchor in ((1, 1.2e-2), (2, 8e-6), (4, 3e-11)):
        guide = anchor * (h / h[-1]) ** order
        left.loglog(h[-3:] * 1000, guide[-3:], "--", color=MUTED, linewidth=1)
        left.annotate(
            f"slope {order}", (h[-3] * 1000, guide[-3]), xytext=(4, 2),
            textcoords="offset points", fontsize=8, color=INK,
        )  # fmt: skip
    left.set(
        title="Error against step", xlabel="Step (ms)", ylabel="Joint-angle error at 1 s (rad)"
    )
    right.set(title="Error against computing time", xlabel="Time in the C++ core (ms)")
    left.legend(fontsize=9, loc="lower right")
    save_figure(figure, "convergence")
    save_results("convergence", {"methods": results})


if __name__ == "__main__":
    main()
