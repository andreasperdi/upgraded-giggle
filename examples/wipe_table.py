"""Six-axis arm wipes a table: control, contact and an energy audit, as a GIF.

Run with ``python examples/wipe_table.py``. It writes docs/figures/demo.gif and
benchmarks/results/wipe_table.json.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline

import rigidarm as ra
from rigidarm.kinematics import link_frames
from rigidarm.robots import six_axis_arm

ROOT = Path(__file__).resolve().parents[1]
DURATION, STEP, FPS = 8.0, 5e-4, 20
TABLE = ra.Plane(height=0.25, stiffness=2e4, dissipation=0.5, friction=0.4)
TOOL_DOWN = np.diag([1.0, -1.0, -1.0])
CENTRE, RADIUS, PRESS = np.array([0.55, 0.0]), 0.12, 0.004


def smooth(x):
    """Quintic blend from 0 to 1 with zero velocity and acceleration at both ends."""
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10 - 15 * x + 6 * x**2)


def desired_position(t):
    """Descend to just below the surface, wipe two circles, lift."""
    lift = 0.15 * (1 - smooth(t / 1.5) + smooth((t - 6.5) / 1.5))
    angle = 4 * np.pi * smooth((t - 1.7) / 4.6)
    x, y = CENTRE + RADIUS * np.array([np.cos(angle), np.sin(angle)])
    return np.array([x, y, TABLE.height - PRESS + lift])


def joint_reference(arm):
    """Inverse kinematics on a 10 ms grid, then a cubic spline through the angles."""
    grid = np.linspace(0, DURATION, round(DURATION / 0.01) + 1)
    q, angles = np.array([0.0, 0.5, 1.4, 0.0, 1.2, 0.0]), []
    for t in grid:
        q = ra.inverse_kinematics(arm, desired_position(t), TOOL_DOWN, q)
        angles.append(q)
    spline = CubicSpline(grid, np.array(angles))
    velocity, acceleration = spline.derivative(1), spline.derivative(2)
    return lambda t: (spline(t), velocity(t), acceleration(t))


def run():
    arm = six_axis_arm()
    reference = joint_reference(arm)
    motors = ra.computed_torque(arm, reference, frequency=20.0)
    q, v, _ = reference(0.0)
    path = ra.simulate(
        arm,
        q,
        v,
        STEP,
        round(DURATION / STEP),
        torque=lambda t, q, v: motors(t, q, v) + TABLE.joint_torque(arm, q, v),
    )
    motor_power, contact_power, normal, tool = [], [], [], []
    for t, q, v in zip(path.t, path.q, path.v, strict=True):
        point, J = ra.tool_jacobian(arm, q)
        velocity = J[3:] @ v
        force = TABLE.force(point, velocity)
        motor_power.append(motors(t, q, v) @ v)
        contact_power.append(force @ velocity)
        normal.append(force[2])
        tool.append(point)
    energy = path.energy(arm).sum(axis=1)
    return {
        "arm": arm,
        "path": path,
        "normal": np.array(normal),
        "tool": np.array(tool),
        "stored": energy - energy[0],
        "motors": cumulative_simpson(motor_power, x=path.t, initial=0),
        "contact": cumulative_simpson(contact_power, x=path.t, initial=0),
    }


def animate(data, target):
    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    blue, orange, aqua = "#257de0", "#f47230", "#00b894"
    arm, path = data["arm"], data["path"]
    stride = round(1 / FPS / STEP)
    frames = range(0, len(path.t), stride)
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": muted})
    figure = plt.figure(figsize=(8.4, 4.4), dpi=90)
    scene = figure.add_axes([0.0, 0.0, 0.54, 0.98], projection="3d")
    top = figure.add_axes([0.63, 0.60, 0.35, 0.31])
    bottom = figure.add_axes([0.63, 0.12, 0.35, 0.31])

    corner_x, corner_y = np.meshgrid([0.35, 0.8], [-0.25, 0.25])
    scene.plot_surface(
        corner_x, corner_y, np.full((2, 2), TABLE.height), color="#c2c2c2", alpha=0.45
    )
    scene.set(xlim=(-0.2, 0.8), ylim=(-0.5, 0.5), zlim=(0, 1.0))
    scene.set_box_aspect((1, 1, 1), zoom=1.3)
    scene.view_init(elev=20, azim=-60)
    scene.set_axis_off()
    (body,) = scene.plot([], [], [], "-", color=blue, linewidth=6, solid_capstyle="round")
    (joints,) = scene.plot([], [], [], "o", color=ink, markersize=5)
    (trace,) = scene.plot([], [], [], "-", color=orange, linewidth=2)
    clock = scene.text2D(0.08, 0.92, "", transform=scene.transAxes)

    for axis in (top, bottom):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color=grid)
        axis.set_axisbelow(True)
        axis.set_xlim(0, DURATION)
        axis.tick_params(colors=muted)
    top.set_title("Normal force on the table (N)", loc="left", fontsize=9, fontweight="bold")
    top.set_ylim(0, 1.15 * data["normal"].max())
    (force_line,) = top.plot([], [], color=blue, linewidth=1.8)
    bottom.set_title("Energy audit (J)", loc="left", fontsize=9, fontweight="bold")
    bottom.set_xlabel("Time (s)")
    supplied = data["motors"] + data["contact"]
    low = min(data[k].min() for k in ("stored", "motors", "contact"))
    high = max(data[k].max() for k in ("stored", "motors", "contact"))
    bottom.set_ylim(low - 0.1 * (high - low), high + 0.45 * (high - low))
    (stored_line,) = bottom.plot([], [], color=blue, linewidth=4, alpha=0.45, label="Stored energy")
    (supplied_line,) = bottom.plot([], [], color=ink, linewidth=1, label="Motor + contact work")
    (contact_line,) = bottom.plot([], [], color=aqua, linewidth=1.8, label="Contact work")
    bottom.legend(fontsize=7, frameon=False, ncols=2, loc="upper left")

    touching = np.where(data["normal"][:, None] > 0, data["tool"], np.nan)

    def draw(k):
        frames_now = link_frames(arm, path.q[k])
        points = np.array([p for _, p in frames_now] + [data["tool"][k]])
        body.set_data_3d(*points.T)
        joints.set_data_3d(*points.T)
        trace.set_data_3d(*touching[: k + 1 : 20].T)
        clock.set_text(f"t = {path.t[k]:.1f} s")
        now = slice(0, k + 1, 10)
        force_line.set_data(path.t[now], data["normal"][now])
        stored_line.set_data(path.t[now], data["stored"][now])
        supplied_line.set_data(path.t[now], supplied[now])
        contact_line.set_data(path.t[now], data["contact"][now])

    animation = FuncAnimation(figure, draw, frames=frames, interval=1000 / FPS)
    animation.save(target, writer=PillowWriter(fps=FPS))
    plt.close(figure)


def main():
    data = run()
    residual = data["stored"] - data["motors"] - data["contact"]
    pressing = (data["path"].t > 2.0) & (data["path"].t < 6.0)
    summary = {
        "step_s": STEP,
        "duration_s": DURATION,
        "mean_normal_force_while_wiping_N": data["normal"][pressing].mean(),
        "peak_normal_force_N": data["normal"].max(),
        "energy_dissipated_by_contact_J": -data["contact"][-1],
        "stored_energy_range_J": np.ptp(data["stored"]),
        "largest_energy_audit_residual_J": np.abs(residual).max(),
    }
    print(json.dumps(summary, indent=2))
    results = ROOT / "benchmarks" / "results" / "wipe_table.json"
    results.write_text(json.dumps(summary, indent=2) + "\n")
    animate(data, ROOT / "docs" / "figures" / "demo.gif")


if __name__ == "__main__":
    main()
