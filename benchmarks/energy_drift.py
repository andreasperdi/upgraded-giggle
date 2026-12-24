"""How does the energy error of each time stepper behave over a long run?

A frictionless double pendulum swings chaotically for 2000 s. Its energy is exactly
constant, so any change is numerical. Errors are divided by the energy the
pendulum could release by coming to rest.
"""

import numpy as np
from common import METHOD_STYLE, plt, save_figure, save_results

import rigidarm as ra
from rigidarm.robots import point_pendulum

ROBOT = point_pendulum([1.0, 1.0], [1.0, 1.0])
START = np.array([2.0, 0.5])
DURATION, WINDOW = 2000.0, 5.0


def relative_error(method, h):
    sample = 0.05
    path, _ = ra.simulate_passive(
        ROBOT, START, np.zeros(2), h, round(DURATION / h), method, every=round(sample / h)
    )
    total = path.energy(ROBOT).sum(axis=1)
    available = total[0] - ra.energy(ROBOT, np.zeros(2), np.zeros(2))[1]
    return path.t, np.abs(total - total[0]) / available


def main():
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    results = {}
    for axis, h in zip(axes, (1e-2, 2.5e-3), strict=True):
        for method, (label, color) in METHOD_STYLE.items():
            try:
                t, error = relative_error(method, h)
            except RuntimeError as problem:
                results[f"{method} h={h}"] = {"failed": str(problem)}
                continue
            block = round(WINDOW / t[1])
            peaks = error[1 : 1 + block * ((len(error) - 1) // block)].reshape(-1, block).max(1)
            times = WINDOW * np.arange(1, len(peaks) + 1)
            axis.loglog(times, peaks, color=color, label=label)
            quarter = len(peaks) // 4
            results[f"{method} h={h}"] = {
                "max_error_first_quarter": peaks[:quarter].max(),
                "max_error_last_quarter": peaks[-quarter:].max(),
            }
        axis.set(title=f"Step {h * 1000:g} ms", xlabel="Simulated time (s)")
    axes[0].set_ylabel(f"Relative energy error (peak in {WINDOW:g} s)")
    axes[0].legend(loc="lower right", fontsize=9)
    save_figure(figure, "energy_drift")
    save_results("energy_drift", {"duration_s": DURATION, "runs": results})


if __name__ == "__main__":
    main()
