"""How much tracking accuracy does an unknown payload cost each controller?

Both controllers believe the arm is empty. The gains of the PD controller are the
diagonal of the mass matrix at the home pose times the computed-torque gains, so the
two have comparable stiffness.
"""

import numpy as np
from common import BLUE, ORANGE, plt, save_figure, save_results

import rigidarm as ra
from rigidarm.robots import six_axis_arm

HOME = np.array([0.2, 0.6, 1.1, 0.1, 1.2, 0.3])
FREQUENCY, AMPLITUDE, RATE = 15.0, 0.3, 2.0
PAYLOADS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]


def reference(t):
    ones = np.ones(6)
    s, c = np.sin(RATE * t), np.cos(RATE * t)
    return (
        HOME + AMPLITUDE * s * ones,
        AMPLITUDE * RATE * c * ones,
        -AMPLITUDE * RATE**2 * s * ones,
    )


def tool_error(controller, payload):
    """RMS tool-position error in millimetres over one period, after a 1 s transient."""
    arm = six_axis_arm(payload)
    q, v, _ = reference(0.0)
    h, period = 1e-3, 2 * np.pi / RATE
    path = ra.simulate(arm, q, v, h, round((1 + period) / h), torque=controller, every=10)
    errors = [
        np.linalg.norm(ra.tool_pose(arm, q)[1] - ra.tool_pose(arm, reference(t)[0])[1])
        for t, q in zip(path.t, path.q, strict=True)
        if t >= 1.0
    ]
    return 1000 * np.sqrt(np.mean(np.square(errors)))


def main():
    empty = six_axis_arm()
    inertia = np.diag(ra.mass_matrix(empty, HOME))
    controllers = {
        "PD + gravity compensation": (
            ra.pd_gravity(empty, reference, FREQUENCY**2 * inertia, 2 * FREQUENCY * inertia),
            ORANGE,
        ),
        "Computed torque": (ra.computed_torque(empty, reference, FREQUENCY), BLUE),
    }
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    results = {}
    for name, (controller, color) in controllers.items():
        errors = [tool_error(controller, m) for m in PAYLOADS]
        axis.plot(PAYLOADS, errors, "o-", color=color, label=name, markersize=6)
        results[name] = errors
    axis.set(
        title="Tracking error with a payload the controller ignores",
        xlabel="Payload (kg)",
        ylabel="RMS tool error (mm)",
        ylim=(0, None),
    )
    axis.legend(fontsize=9)
    save_figure(figure, "payload_error")
    save_results("payload_error", {"payload_kg": PAYLOADS, "rms_tool_error_mm": results})


if __name__ == "__main__":
    main()
