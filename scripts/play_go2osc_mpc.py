"""Try phase-rate-only MPC with a Go2Osc policy's own velocity estimator.

Example:
    uv run --frozen scripts/play_go2osc_mpc.py \
        --load_run mixed_gait_forward_500_b60bed9 --checkpoint 500 \
        --target-speed 0.5
"""

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch

from gym.envs.go2.gait_phase_controller import GAIT_OFFSETS
from gym.envs.go2.phase2.kinematics import foot_positions
from gym.envs.go2.phase2.mpc_controller import FreePhaseRateMPC, PhaseRateMPC
from play import get_play_args, setup


@dataclass
class MPCTargets:
    forward: float = 0.5
    lateral: float = 0.0
    yaw: float = 0.0
    forward_limits: tuple[float, float] = (0.0, 1.0)
    lateral_limit: float = 0.3
    yaw_limit: float = 0.6

    def on_key(self, keycode):
        changes = {
            ord("I"): (0.05, 0.0, 0.0),
            ord("K"): (-0.05, 0.0, 0.0),
            ord("J"): (0.0, 0.05, 0.0),
            ord("L"): (0.0, -0.05, 0.0),
            ord("N"): (0.0, 0.0, 0.10),
            ord("M"): (0.0, 0.0, -0.10),
        }
        if keycode == ord("0"):
            self.forward, self.lateral, self.yaw = 0.5, 0.0, 0.0
        elif keycode in changes:
            dx, dy, dyaw = changes[keycode]
            self.forward = round(
                min(
                    self.forward_limits[1],
                    max(self.forward_limits[0], self.forward + dx),
                ),
                2,
            )
            self.lateral = round(
                min(self.lateral_limit, max(-self.lateral_limit, self.lateral + dy)),
                2,
            )
            self.yaw = round(
                min(self.yaw_limit, max(-self.yaw_limit, self.yaw + dyaw)), 2
            )
        else:
            return False
        print(
            f"MPC target: forward={self.forward:.2f}, lateral={self.lateral:.2f} m/s, "
            f"yaw={self.yaw:.2f} rad/s",
            flush=True,
        )
        return True


def heading_from_quaternion(quaternion):
    x, y, z, w = quaternion.tolist()
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def plot_trace(trace, path):
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 2, figsize=(13, 15), constrained_layout=True)
    t = trace["time"]
    for label, key in (
        ("Target", "target_xy"),
        ("Actual", "actual_xy"),
        ("Estimated odometry", "estimated_xy"),
    ):
        axes[0, 0].plot(*zip(*trace[key]), label=label)
    axes[0, 0].set(
        title="Planar trajectory", xlabel="World x (m)", ylabel="World y (m)"
    )
    axes[0, 0].axis("equal")
    axes[0, 0].legend()

    for ax, index, title, units in (
        (axes[0, 1], 0, "Forward velocity", "m/s"),
        (axes[1, 0], 1, "Lateral velocity", "m/s"),
        (axes[1, 1], 2, "Yaw rate", "rad/s"),
    ):
        ax.plot(t, [row[index] for row in trace["targets"]], label="Target")
        ax.plot(t, [row[index] for row in trace["actual_velocity"]], label="Actual")
        if index < 2:
            ax.plot(
                t,
                [row[index] for row in trace["estimated_velocity"]],
                label="Estimated",
                alpha=0.8,
            )
        ax.set(title=title, xlabel="Time (s)", ylabel=units)
        ax.legend()

    for leg, name in enumerate(("FL", "FR", "RL", "RR")):
        axes[2, 0].plot(t, [row[leg] for row in trace["rates"]], label=name)
        axes[2, 1].plot(t, [row[leg] for row in trace["phases"]], label=name)
    axes[2, 0].set(title="MPC requested leg rates", xlabel="Time (s)", ylabel="Hz")
    axes[2, 1].set(title="Oscillator phases", xlabel="Time (s)", ylabel="rad")
    axes[2, 0].legend()
    axes[2, 1].legend()
    force_targets = trace["target_force_vector"]
    for leg, name in enumerate(("FL", "FR", "RL", "RR")):
        axes[3, 0].plot(t, [row[3 * leg] for row in force_targets], label=name)
        axes[3, 1].plot(t, [row[3 * leg + 1] for row in force_targets], label=name)
    axes[3, 0].set(
        title="Requested forward foot force", xlabel="Time (s)", ylabel="Body weights"
    )
    axes[3, 1].set(
        title="Requested lateral foot force", xlabel="Time (s)", ylabel="Body weights"
    )
    axes[3, 0].legend()
    axes[3, 1].legend()
    fig.savefig(path, dpi=160)
    print(f"Saved MPC plot: {path}")
    return fig


def plot_gait_trace(trace, path, gait):
    import matplotlib.pyplot as plt
    import numpy as np

    time = np.asarray(trace["time"])
    actual_phase = np.asarray(trace["phases"])
    desired_phase = np.asarray(trace["desired_phases"])
    measured_force = np.asarray(trace["measured_grf"])
    desired_force = np.asarray(trace["target_grf"])
    if gait == "free":
        fig, force_axes = plt.subplots(
            4, 1, figsize=(13, 10), sharex=True, constrained_layout=True
        )
        fig.suptitle("Free gait: oscillator force target versus measured foot force")
    else:
        phase_error = np.arctan2(
            np.sin(actual_phase - desired_phase),
            np.cos(actual_phase - desired_phase),
        )
        actual_cycles = np.unwrap(actual_phase, axis=0) / (2 * math.pi)
        desired_cycles = np.unwrap(desired_phase, axis=0) / (2 * math.pi)
        fig, axes = plt.subplots(
            4, 2, figsize=(13, 12), sharex="col", constrained_layout=True
        )
        fig.suptitle(f"{gait.capitalize()} gait tracking")
        phase_axes = axes[:, 0]
        force_axes = axes[:, 1]
    for leg, name in enumerate(("FL", "FR", "RL", "RR")):
        force_rmse = np.sqrt(
            np.mean((measured_force[:, leg] - desired_force[:, leg]) ** 2)
        )
        if gait != "free":
            phase_rmse_deg = math.degrees(np.sqrt(np.mean(phase_error[:, leg] ** 2)))
            phase_axes[leg].plot(time, desired_cycles[:, leg], label="Desired phase")
            phase_axes[leg].plot(
                time, actual_cycles[:, leg], label="Actual phase", alpha=0.8
            )
            phase_axes[leg].set(
                ylabel=f"{name} cycles",
                title=f"{name}: phase RMSE {phase_rmse_deg:.1f}°",
            )
        force_axes[leg].plot(time, desired_force[:, leg], label="Desired force")
        force_axes[leg].plot(
            time, measured_force[:, leg], label="Measured force", alpha=0.8
        )
        force_axes[leg].set(
            ylabel="Body weights", title=f"{name}: force RMSE {force_rmse:.3f}"
        )
    if gait != "free":
        phase_axes[0].legend()
        phase_axes[-1].set_xlabel("Time (s)")
    force_axes[0].legend()
    force_axes[-1].set_xlabel("Time (s)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    print(f"Saved gait-following plot: {path}")
    return fig


def plot_gait_contacts(trace, path, gait):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    time = np.asarray(trace["time"])
    measured_force = np.asarray(trace["measured_grf"])
    desired_force = np.asarray(trace["target_grf"])
    threshold = 0.05  # Body weights; same cutoff as compare_go2osc_gait.py.
    target_contact = desired_force > threshold
    actual_contact = measured_force > threshold
    names = ("FL", "FR", "RL", "RR")
    agreement = (target_contact == actual_contact).mean(axis=0) * 100

    fig, ax = plt.subplots(figsize=(13, 4.5), constrained_layout=True)
    dt = time[1] - time[0] if len(time) > 1 else time[0]
    edges = np.r_[time - dt / 2, time[-1] + dt / 2]

    def contact_intervals(mask):
        transitions = np.diff(np.r_[False, mask, False].astype(int))
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1)
        return [
            (edges[start], edges[end] - edges[start])
            for start, end in zip(starts, ends)
        ]

    for leg in range(4):
        ax.broken_barh(
            contact_intervals(target_contact[:, leg]),
            (leg - 0.30, 0.60),
            facecolors="#a6cbe2",
        )
        ax.broken_barh(
            contact_intervals(actual_contact[:, leg]),
            (leg - 0.11, 0.22),
            facecolors="#ff7f0e",
        )
    ax.set_yticks(
        range(4),
        [f"{name} ({agreement[leg]:.0f}% match)" for leg, name in enumerate(names)],
    )
    ax.set_xlim(0, edges[-1])
    ax.set_ylim(3.5, -0.5)
    ax.grid(axis="x", alpha=0.25)
    ax.set(
        title=f"{gait.capitalize()} gait: desired versus actual foot contact",
        xlabel=f"Time (s) · contact threshold = {threshold:.2f} body weights",
    )
    ax.legend(
        handles=[
            Patch(facecolor="#a6cbe2", label="Desired contact"),
            Patch(facecolor="#ff7f0e", label="Actual contact"),
        ],
        loc="upper right",
        ncol=2,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    print(f"Saved gait contact plot: {path}")
    return fig


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-speed",
        "--target-forward",
        dest="target_speed",
        type=float,
        default=0.5,
    )
    parser.add_argument("--target-lateral", type=float, default=0.0)
    parser.add_argument("--target-yaw", type=float, default=0.0)
    parser.add_argument("--policy-command-speed", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--frequency", type=float, default=2.0)
    parser.add_argument(
        "--gait", choices=("free", "trot", "walk", "pace", "bound"), default="free"
    )
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument(
        "--no-mpc",
        action="store_true",
        help="Hold the same gait at fixed frequency for comparison",
    )
    parser.add_argument("--plot-dir", type=Path, default=Path("logs/go2osc/mpc_plots"))
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Open plot windows after saving (requires a working graphical display)",
    )
    parser.add_argument(
        "--no-show-plot",
        action="store_true",
        help="Save plots without opening windows (the default)",
    )
    options, playback_args = parser.parse_known_args()
    if options.policy_command_speed is not None:
        parser.error("--policy-command-speed is obsolete; use --target-speed")
    if not all(
        math.isfinite(value)
        for value in (options.target_speed, options.target_lateral, options.target_yaw)
    ):
        parser.error("velocity targets must be finite")
    if not math.isfinite(options.seconds) or options.seconds <= 0:
        parser.error("--seconds must be positive")

    args = get_play_args(
        ["--task", "go2osc", "--device", "cpu", "--num_envs", "1", *playback_args]
    )
    if not (options.show_plot and not options.no_show_plot and not args.headless):
        import matplotlib

        matplotlib.use("Agg")
    if (
        args.task != "go2osc"
        or args.device != "cpu"
        or args.num_envs != 1
        or args.backend != "mujoco"
    ):
        parser.error("use --task go2osc --device cpu --num_envs 1 --backend mujoco")
    env, runner = setup(args)
    try:
        actor = runner.alg.actor
        if not hasattr(actor, "estimate"):
            raise RuntimeError(
                "The selected checkpoint has no built-in velocity estimator"
            )
        ranges = env.cfg.commands.ranges
        lower, upper = ranges.lin_vel_x
        if not lower <= options.target_speed <= upper:
            parser.error(f"--target-speed must be in [{lower}, {upper}] m/s")
        if not -ranges.lin_vel_y <= options.target_lateral <= ranges.lin_vel_y:
            parser.error(f"--target-lateral must be in ±{ranges.lin_vel_y} m/s")
        if not -ranges.yaw_vel <= options.target_yaw <= ranges.yaw_vel:
            parser.error(f"--target-yaw must be in ±{ranges.yaw_vel} rad/s")

        controller = (
            FreePhaseRateMPC(env, options.frequency)
            if options.gait == "free"
            else PhaseRateMPC(env, options.gait, options.frequency)
        )
        if options.gait != "free":
            print(
                "Fixed-gait comparison optimizes forward speed only; "
                "lateral and yaw targets do not affect its plan."
            )
        env.gait_phase_controller = controller
        offsets = None
        if options.gait == "free":
            # setup() initialized the training-time randomized gait controller;
            # start this comparison from independent phases instead.
            env.phase[0] = 2 * math.pi * torch.rand_like(env.phase[0])
        else:
            offsets = env.phase.new_tensor(GAIT_OFFSETS[options.gait])
            env.phase[0] = (env.phase[0, 0] + offsets).remainder(2 * math.pi)
        controller.reset(torch.ones(1, dtype=torch.bool, device=env.device))
        env.force_vector_override = True
        env.force_vector_ratios[0, :, :2] = 0.0
        env.force_vector_ratios[0, :, 2] = 1.0
        targets = MPCTargets(
            options.target_speed,
            options.target_lateral,
            options.target_yaw,
            forward_limits=(lower, upper),
            lateral_limit=ranges.lin_vel_y,
            yaw_limit=ranges.yaw_vel,
        )
        env._update_oscillator_observations()
        if args.keyboard and not args.headless:
            previous_key_callback = env._backend._viewer_key_callback

            def on_key(keycode):
                if not targets.on_key(keycode) and previous_key_callback is not None:
                    previous_key_callback(keycode)

            env._backend._viewer_key_callback = on_key
            print(
                "MPC keys: I/K forward ±0.05 m/s; J/L lateral ±0.05 m/s; "
                "N/M yaw ±0.10 rad/s; 0 resets targets; Esc closes viewer"
            )

        tracking_error = torch.zeros(3)
        estimate_error = torch.zeros(2)
        phase_error = 0.0
        rate_change = 0.0
        actual_speeds = []
        estimated_speeds = []
        rates = []
        steps = 0
        initial_xy = env.root_states[0, :2].tolist()
        target_xy = initial_xy.copy()
        estimated_xy_world = initial_xy.copy()
        target_heading = heading_from_quaternion(env.base_quat[0])
        estimated_heading = target_heading
        trace = {
            "time": [],
            "targets": [],
            "actual_velocity": [],
            "estimated_velocity": [],
            "rates": [],
            "phases": [],
            "desired_phases": [],
            "measured_grf": [],
            "target_grf": [],
            "target_force_vector": [],
            "target_xy": [initial_xy],
            "actual_xy": [initial_xy],
            "estimated_xy": [initial_xy],
        }
        print(
            f"MPC {'off' if options.no_mpc else 'on'}; gait={options.gait}; "
            f"target=({targets.forward:.2f}, {targets.lateral:.2f}) m/s, "
            f"yaw={targets.yaw:.2f} rad/s; policy receives force targets only"
        )
        try:
            for _ in range(round(options.seconds / env.dt)):
                target_vector = env.phase.new_tensor(
                    (targets.forward, targets.lateral, targets.yaw)
                )
                obs = runner.get_obs(runner.actor_cfg["obs"])
                estimated_xy, _ = actor.estimate(obs)
                measured = torch.cat(
                    (env.base_lin_vel[0, :2], env.base_ang_vel[0, 2:3])
                ).clone()
                actual_speeds.append(measured.tolist())
                estimated_speeds.append(estimated_xy[0].tolist())
                tracking_error += (measured - target_vector).square()
                estimate_error += (estimated_xy[0] - measured[:2]).square()
                previous_rate = controller.current_rate[0].clone()
                if not options.no_mpc:
                    if options.gait == "free":
                        rate = controller.plan(
                            env.phase[0],
                            foot_positions(env.dof_pos[0]),
                            estimated_xy[0],
                            measured[2],
                            target_vector,
                            env.phase_frequency[0],
                        )
                    else:
                        rate = controller.plan(estimated_xy[0], targets.forward)
                    controller.set_rate(rate)
                if options.gait == "free":
                    env.force_vector_ratios[0] = controller.force_ratios()
                env._update_oscillator_observations()
                actions = runner.get_inference_actions()
                if not torch.isfinite(actions).all():
                    raise RuntimeError("Policy returned nonfinite actions")
                runner.set_actions(runner.actor_cfg["actions"], actions)
                env.step()
                rates.append(controller.current_rate[0].clone())
                dt = env.dt
                target_heading += targets.yaw * dt
                target_xy[0] += dt * (
                    math.cos(target_heading) * targets.forward
                    - math.sin(target_heading) * targets.lateral
                )
                target_xy[1] += dt * (
                    math.sin(target_heading) * targets.forward
                    + math.cos(target_heading) * targets.lateral
                )
                estimated_heading += measured[2].item() * dt
                estimated_xy_world[0] += dt * (
                    math.cos(estimated_heading) * estimated_xy[0, 0].item()
                    - math.sin(estimated_heading) * estimated_xy[0, 1].item()
                )
                estimated_xy_world[1] += dt * (
                    math.sin(estimated_heading) * estimated_xy[0, 0].item()
                    + math.cos(estimated_heading) * estimated_xy[0, 1].item()
                )
                trace["time"].append((steps + 1) * dt)
                trace["targets"].append(target_vector.tolist())
                trace["actual_velocity"].append(measured.tolist())
                trace["estimated_velocity"].append(
                    [*estimated_xy[0].tolist(), measured[2].item()]
                )
                trace["rates"].append(controller.current_rate[0].tolist())
                trace["phases"].append(env.phase[0].tolist())
                if offsets is not None:
                    desired_phase = (controller.reference_phase[0] + offsets).remainder(
                        2 * math.pi
                    )
                else:
                    desired_phase = env.phase[0]
                trace["desired_phases"].append(desired_phase.tolist())
                trace["measured_grf"].append(env.measured_grf[0].tolist())
                trace["target_grf"].append(env.target_grf[0].tolist())
                trace["target_force_vector"].append(env.target_force_vector[0].tolist())
                trace["target_xy"].append(target_xy.copy())
                trace["actual_xy"].append(env.root_states[0, :2].tolist())
                trace["estimated_xy"].append(estimated_xy_world.copy())
                if offsets is not None:
                    relative = env.phase[0] - desired_phase
                    phase_error += (
                        torch.atan2(relative.sin(), relative.cos())
                        .square()
                        .mean()
                        .item()
                    )
                rate_change += (
                    (controller.current_rate[0] - previous_rate).square().mean().item()
                )
                steps += 1
                if env.terminated.item():
                    print(f"Terminated after {steps * env.dt:.2f} s")
                    break
                viewer = getattr(env._backend, "_viewer", None)
                if env.exit or (viewer is not None and not viewer.is_running()):
                    print("Viewer closed")
                    break
        except KeyboardInterrupt:
            print("Stopped by Ctrl-C")

        if steps:
            actual_mean = torch.tensor(actual_speeds).mean(dim=0)
            estimated_mean = torch.tensor(estimated_speeds).mean(dim=0)
            tracking_rmse = (tracking_error / steps).sqrt()
            estimator_rmse = (estimate_error / steps).sqrt()
            print(f"Ran {steps * env.dt:.2f} s")
            print(f"Actual mean vx/vy/yaw: {actual_mean.tolist()}")
            print(
                f"Estimated mean vx/vy: {estimated_mean.tolist()}; "
                f"target RMSE vx/vy/yaw: {tracking_rmse.tolist()}; "
                f"estimator RMSE vx/vy: {estimator_rmse.tolist()}"
            )
            if offsets is not None:
                phase_rmse_deg = math.degrees(math.sqrt(phase_error / steps))
                print(f"Gait phase RMSE {phase_rmse_deg:.1f} deg")
            else:
                relative = (env.phase[0] - env.phase[0, 0]).remainder(2 * math.pi)
                print("Final leg offsets (FL, FR, RL, RR), degrees:")
                print(torch.rad2deg(relative).tolist())
            print(
                f"Mean rate change {math.sqrt(rate_change / steps):.3f} Hz; "
                f"last rates {rates[-1].tolist()} Hz"
            )
            if options.summary_json is not None:
                summary = {
                    "seed": args.seed,
                    "gait": options.gait,
                    "mpc": not options.no_mpc,
                    "requested_seconds": options.seconds,
                    "elapsed_seconds": steps * env.dt,
                    "terminated": bool(env.terminated.item()),
                    "target": [targets.forward, targets.lateral, targets.yaw],
                    "velocity_rmse": tracking_rmse.tolist(),
                    "estimator_rmse": estimator_rmse.tolist(),
                    "mean_velocity": actual_mean.tolist(),
                    "mean_rate_change_hz": math.sqrt(rate_change / steps),
                }
                options.summary_json.parent.mkdir(parents=True, exist_ok=True)
                options.summary_json.write_text(json.dumps(summary, indent=2) + "\n")
                print(f"Saved MPC summary: {options.summary_json.resolve()}")
            if options.no_plots:
                return
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_path = (
                options.plot_dir / f"mpc_{args.load_run or 'latest'}_{stamp}.png"
            ).resolve()
            figures = [plot_trace(trace, plot_path)]
            gait_plot_path = plot_path.with_name(f"{plot_path.stem}_gait.png")
            figures.append(plot_gait_trace(trace, gait_plot_path, options.gait))
            gait_contact_path = plot_path.with_name(
                f"{plot_path.stem}_gait_contact.png"
            )
            figures.append(plot_gait_contacts(trace, gait_contact_path, options.gait))
            import matplotlib.pyplot as plt

            try:
                if options.show_plot and not options.no_show_plot and not args.headless:
                    plt.show()
            finally:
                for figure in figures:
                    plt.close(figure)
    finally:
        env._backend.close()


if __name__ == "__main__":
    main()
