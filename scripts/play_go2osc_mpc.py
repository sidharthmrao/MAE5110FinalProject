"""Try per-leg phase-rate and shared-force MPC with Go2Osc's velocity estimator.

Example:
    uv run --frozen scripts/play_go2osc_mpc.py \
        --load_run NEW_SIGNED_PHASE_RUN --checkpoint 2000 \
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
from gym.envs.go2.stair_impulse_mpc import stair_impulse


@dataclass
class MPCTargets:
    forward: float = 0.5
    lateral: float = 0.0
    yaw: float = 0.0
    forward_limits: tuple[float, float] = (-1.0, 1.0)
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


def measured_force_vector(env):
    """Four measured foot forces in the robot's heading frame, in body weights."""
    weight = 9.81 * env._backend.link_mass[0].sum()
    world = (env.contact_forces[0, env.feet_indices] / weight).clamp(-3.0, 3.0)
    heading = heading_from_quaternion(env.base_quat[0])
    cosine, sine = math.cos(heading), math.sin(heading)
    return torch.stack(
        (
            cosine * world[:, 0] + sine * world[:, 1],
            -sine * world[:, 0] + cosine * world[:, 1],
            world[:, 2],
        ),
        dim=-1,
    )


def force_diagnostics(trace, dt, contact_threshold=0.05):
    measured = torch.tensor(trace["measured_force_vector"])
    vertical_target = torch.tensor(trace["target_grf"])
    forward_target = torch.tensor(trace["target_forward_grf"])
    vertical = measured[:, :, 2]
    forward = measured[:, :, 0]
    stance = torch.tensor(trace["phases"]).sin() < 0
    contact = vertical > contact_threshold
    denominator = stance.sum(dim=0) + contact.sum(dim=0)
    contact_f1 = 2 * (stance & contact).sum(dim=0) / denominator.clamp_min(1)
    support = vertical.sum(dim=1)
    forward_net = forward.sum(dim=1)
    vertical_speed = torch.tensor(trace["world_vertical_speed"])
    return {
        "contact_threshold_bw": contact_threshold,
        "contact_f1_per_foot": [
            score if count else None
            for score, count in zip(contact_f1.tolist(), denominator.tolist())
        ],
        "mean_total_vertical_bw": support.mean().item(),
        "mean_requested_vertical_bw": vertical_target.sum(dim=1).mean().item(),
        "total_vertical_rmse_to_one_bw": (support - 1).square().mean().sqrt().item(),
        "world_vertical_speed_rms_m_s": vertical_speed.square().mean().sqrt().item(),
        "mean_forward_force_bw": forward_net.mean().item(),
        "mean_requested_forward_bw": forward_target.sum(dim=1).mean().item(),
        "forward_impulse_error_per_foot_bw_s": (
            dt * (forward - forward_target).sum(dim=0)
        ).tolist(),
        "forward_braking_impulse_bw_s": (dt * (-forward_net).clamp_min(0).sum()).item(),
        "forward_propulsive_impulse_bw_s": (dt * forward_net.clamp_min(0).sum()).item(),
    }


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
    for leg, name in enumerate(("FL", "FR", "RL", "RR")):
        axes[3, 0].plot(t, [row[leg] for row in trace["target_grf"]], label=name)
        axes[3, 1].plot(t, [row[leg] for row in trace["phase_rates"]], label=name)
    axes[3, 0].set(title="Vertical force target", xlabel="Time (s)", ylabel="Body weights")
    axes[3, 1].set(title="Signed phase rate", xlabel="Time (s)", ylabel="Hz")
    axes[3, 0].legend()
    axes[3, 1].legend()
    fig.savefig(path, dpi=160)
    print(f"Saved MPC plot: {path}")
    return fig


def plot_force_vectors(trace, path):
    """Compare requested and measured 3D force on each foot."""
    import matplotlib.pyplot as plt
    import numpy as np

    time = np.asarray(trace["time"])
    requested = np.asarray(trace["target_grf"])
    measured = np.asarray(trace["measured_force_vector"]).reshape(-1, 4, 3)
    forward_target = np.asarray(trace["target_forward_grf"])
    fig, axes = plt.subplots(4, 3, figsize=(16, 12), sharex=True, constrained_layout=True)
    for leg, leg_name in enumerate(("FL", "FR", "RL", "RR")):
        for axis, axis_name in enumerate(("forward", "lateral", "vertical")):
            chart = axes[leg, axis]
            if axis == 2:
                chart.plot(time, requested[:, leg], label="Vertical target")
            elif axis == 0:
                chart.plot(time, forward_target[:, leg], label="Forward target")
            chart.plot(time, measured[:, leg, axis], label="Measured", linewidth=1.0)
            chart.axhline(0, color="gray", linewidth=0.5)
            chart.set(title=f"{leg_name} {axis_name}", ylabel="Body weights")
            if leg == 3:
                chart.set_xlabel("Time (s)")
    axes[0, 0].legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    print(f"Saved force-vector comparison: {path}")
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
    desired_phase = np.asarray(trace["desired_phases"])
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
    parser.add_argument(
        "--seconds", type=float, default=8.0,
        help="Headless run duration; the visual runner continues until Ctrl-C",
    )
    parser.add_argument(
        "--no-mpc",
        action="store_true",
        help="Hold the same gait at fixed frequency for comparison",
    )
    parser.add_argument("--plot-dir", type=Path, default=Path("logs/go2osc/mpc_plots"))
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--trace-json", type=Path, default=None,
                        help="Save time series for paired evaluations")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--initial-trot", action="store_true",
        help="Start free-gait playback from coordinated trot phases.",
    )
    parser.add_argument(
        "--oracle-velocity", action="store_true",
        help="Feed simulated planar velocity to MPC for an estimator ablation.",
    )
    parser.add_argument(
        "--open-loop-impulse", type=float,
        help="Hold this Go2Osc impulse command in BW·s; requires --no-mpc.",
    )
    parser.add_argument("--stair-rise", type=float, help="Three-tread stair rise in metres.")
    parser.add_argument(
        "--terrain-aware", action="store_true", help="Plan impulse using stair geometry."
    )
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
    if options.initial_trot and options.gait != "free":
        parser.error("--initial-trot applies to free gait")
    if options.oracle_velocity and options.no_mpc:
        parser.error("--oracle-velocity requires MPC")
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
    impulse_task = args.task in {"go2osc_impulse", "go2osc_stairs"}
    if args.task == "go2osc_stairs" and options.stair_rise is None:
        parser.error("choose a playback stair height with --stair-rise")
    staircase = None
    if options.stair_rise is not None:
        if (
            not impulse_task
            or not math.isfinite(options.stair_rise)
            or options.stair_rise <= 0
        ):
            parser.error("--stair-rise requires go2osc_impulse and a positive finite rise")
        if options.target_speed <= 0:
            parser.error("stair trials require a positive approach speed")
        staircase = (0.75, 0.35, options.stair_rise, 3)
    if options.terrain_aware and (staircase is None or options.no_mpc):
        parser.error("--terrain-aware requires stairs and velocity control")
    if impulse_task and (options.gait != "trot" or options.target_lateral or options.target_yaw):
        parser.error("go2osc_impulse requires --gait trot and straight-line targets")
    if options.open_loop_impulse is not None and (
        not impulse_task or not options.no_mpc or not math.isfinite(options.open_loop_impulse)
    ):
        parser.error("--open-loop-impulse requires go2osc_impulse, --no-mpc and a finite command")
    if not (options.show_plot and not options.no_show_plot and not args.headless):
        import matplotlib

        matplotlib.use("Agg")
    if (
        args.task not in {"go2osc", "go2osc_impulse", "go2osc_stairs"}
        or args.device != "cpu"
        or args.num_envs != 1
        or args.backend != "mujoco"
    ):
        parser.error("use a Go2Osc task with --device cpu --num_envs 1 --backend mujoco")
    if args.gait is not None:
        parser.error("use --gait on this script rather than passing it to play.py")

    env, runner = setup(args, staircase=staircase)
    try:
        reached_treads = {}
        floor_contacts = None
        goal_x = None
        if staircase is not None:
            from scripts.play_go2mpc import track_floor_contacts

            floor_contacts = track_floor_contacts(env, reached_treads=reached_treads)
            start, tread, _, count = staircase
            goal_x = start + (count - 1) * tread + 1.5 * tread
        if impulse_task:
            env.begin_manual_impulse()
            if (
                options.open_loop_impulse is not None
                and abs(options.open_loop_impulse) > env.cfg.impulse.limit_bw_s
            ):
                parser.error("--open-loop-impulse exceeds the trained command limit")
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
        if options.gait != "free" and not impulse_task:
            print(
                "Fixed-gait comparison optimizes forward speed only; "
                "lateral and yaw targets do not affect its plan."
            )
        env.gait_phase_controller = controller
        offsets = None
        if options.gait == "free":
            # setup() initialized the training-time randomized gait controller;
            # use the same sampled reference and RNG stream for both starts.
            initial_phase = 2 * math.pi * torch.rand_like(env.phase[0])
            if options.initial_trot:
                initial_phase = initial_phase[0] + env.phase.new_tensor(
                    GAIT_OFFSETS["trot"]
                )
            env.phase[0] = initial_phase.remainder(2 * math.pi)
        else:
            offsets = env.phase.new_tensor(GAIT_OFFSETS[options.gait])
            env.phase[0] = (env.phase[0, 0] + offsets).remainder(2 * math.pi)
        controller.reset(torch.ones(1, dtype=torch.bool, device=env.device))
        env.peak_force_override = True
        if options.gait == "free":
            env.peak_force_command[0] = controller.peak_force_command
        else:
            env.peak_force_command.fill_(env.cfg.osc.amplitude)
        targets = MPCTargets(
            options.target_speed,
            options.target_lateral,
            options.target_yaw,
            forward_limits=(lower, upper),
            lateral_limit=0.0 if impulse_task else ranges.lin_vel_y,
            yaw_limit=0.0 if impulse_task else ranges.yaw_vel,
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
        ever_terminated = False
        episode_end_reported = False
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
            "target_forward_grf": [],
            "phase_rates": [],
            "measured_force_vector": [],
            "world_vertical_speed": [],
            "target_xy": [initial_xy],
            "actual_xy": [initial_xy],
            "estimated_xy": [initial_xy],
        }
        impulse_windows = []
        controller_label = (
            ("Open-loop impulse" if options.no_mpc else "Velocity-to-impulse control")
            if impulse_task else f"MPC {'off' if options.no_mpc else 'on'}"
        )
        policy_inputs = (
            "signed impulse, window progress and trot phases"
            if impulse_task else "shared peak force and signed phase rates"
        )
        print(
            f"{controller_label}; gait={options.gait}; "
            f"target=({targets.forward:.2f}, {targets.lateral:.2f}) m/s, "
            f"yaw={targets.yaw:.2f} rad/s; policy receives {policy_inputs}"
        )
        try:
            headless_step_limit = round(options.seconds / env.dt)
            while not args.headless or steps < headless_step_limit:
                target_vector = env.phase.new_tensor(
                    (targets.forward, targets.lateral, targets.yaw)
                )
                if goal_x is not None:
                    remaining = goal_x - env.root_states[0, 0].item()
                    target_vector[0] = min(targets.forward, max(-0.15, 1.2 * remaining))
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
                if impulse_task:
                    if env.impulse_step.item() == 0:
                        if options.no_mpc:
                            env.set_impulse(options.open_loop_impulse or 0.0)
                        else:
                            velocity = measured[0] if options.oracle_velocity else estimated_xy[0, 0]
                            if options.terrain_aware:
                                env.set_impulse(stair_impulse(
                                    env.root_states[0, 0].item(), velocity.item(),
                                    targets.forward, staircase, goal_x,
                                    env.impulse_window_steps * env.dt, env.cfg.impulse.limit_bw_s,
                                ))
                            else:
                                env.set_velocity_impulse(target_vector[0].item(), velocity.item())
                elif not options.no_mpc:
                    planner_velocity = (
                        measured[:2] if options.oracle_velocity else estimated_xy[0]
                    )
                    if options.gait == "free":
                        rate = controller.plan(
                            env.phase[0],
                            foot_positions(env.dof_pos[0]),
                            planner_velocity,
                            measured[2],
                            target_vector,
                            env.phase_frequency[0],
                        )
                    else:
                        rate = controller.plan(planner_velocity, targets.forward)
                    controller.set_rate(rate)
                if options.gait == "free":
                    env.peak_force_command[0] = controller.peak_force_command
                env._update_oscillator_observations()
                actions = runner.get_inference_actions()
                if not torch.isfinite(actions).all():
                    raise RuntimeError("Policy returned nonfinite actions")
                runner.set_actions(runner.actor_cfg["actions"], actions)
                env.step()
                if impulse_task and env.impulse_complete.item() and not env.terminated.item():
                    impulse_windows.append({
                        "end_s": (steps + 1) * env.dt,
                        "command_bw_s": env.completed_command.item(),
                        "measured_bw_s": env.completed_impulse.item(),
                    })
                rates.append(controller.current_rate[0].clone())
                dt = env.dt
                target_heading += targets.yaw * dt
                forward_reference = target_vector[0].item()
                target_xy[0] += dt * (
                    math.cos(target_heading) * forward_reference
                    - math.sin(target_heading) * targets.lateral
                )
                target_xy[1] += dt * (
                    math.sin(target_heading) * forward_reference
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
                trace["target_forward_grf"].append(env.target_forward_grf[0].tolist())
                trace["phase_rates"].append(env.phase_frequency[0].tolist())
                trace["measured_force_vector"].append(measured_force_vector(env).tolist())
                trace["world_vertical_speed"].append(env.root_states[0, 9].item())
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
                terminated = bool(env.terminated.item())
                timed_out = bool(env.timed_out.item())
                ever_terminated |= terminated
                if terminated or timed_out:
                    if not episode_end_reported:
                        reason = "Terminated" if terminated else "Episode timed out"
                        print(f"{reason} after {steps * env.dt:.2f} s")
                        if not args.headless:
                            print("Visual simulation continues; press Ctrl-C to stop")
                    episode_end_reported = True
                    if args.headless:
                        break
                else:
                    episode_end_reported = False
                if env.exit:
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
            requested_forces = torch.tensor(trace["target_grf"])
            measured_forces = torch.tensor(trace["measured_force_vector"])
            force_rmse = (measured_forces[:, :, 2] - requested_forces).square().mean(dim=0).sqrt()
            print(f"Vertical foot-force RMSE (body weights): {force_rmse.tolist()}")
            forward_rmse = (measured_forces[:, :, 0] - torch.tensor(
                trace["target_forward_grf"])).square().mean(dim=0).sqrt()
            if not impulse_task:
                print(f"Forward foot-force RMSE (body weights): {forward_rmse.tolist()}")
            if options.summary_json is not None:
                summary = {
                    "seed": env.cfg.seed,
                    "gait": options.gait,
                    "initial_trot": options.initial_trot or options.gait == "trot",
                    "mpc": not options.no_mpc,
                    "oracle_velocity": options.oracle_velocity,
                    "requested_seconds": options.seconds if args.headless else None,
                    "elapsed_seconds": steps * env.dt,
                    "terminated": ever_terminated,
                    "target": [targets.forward, targets.lateral, targets.yaw],
                    "velocity_rmse": tracking_rmse.tolist(),
                    "estimator_rmse": estimator_rmse.tolist(),
                    "mean_velocity": actual_mean.tolist(),
                    "mean_rate_change_hz": math.sqrt(rate_change / steps),
                    "vertical_force_rmse": force_rmse.tolist(),
                    "forward_force_rmse": forward_rmse.tolist(),
                    **force_diagnostics(trace, env.dt),
                }
                if impulse_task:
                    error_sq = [
                        (w["measured_bw_s"] - w["command_bw_s"]) ** 2
                        for w in impulse_windows
                    ]
                    summary.update(
                        controller="velocity_impulse" if not options.no_mpc else "open_loop",
                        impulse_windows=impulse_windows,
                        impulse_rmse_bw_s=(
                            math.sqrt(sum(error_sq) / len(error_sq)) if error_sq else None
                        ),
                    )
                    for key in (
                        "forward_force_rmse", "mean_requested_forward_bw",
                        "forward_impulse_error_per_foot_bw_s",
                    ):
                        del summary[key]
                if staircase is not None:
                    feet = env.robot_layout.body_groups["feet"]
                    final_x, final_y = env.root_states[0, :2].tolist()
                    final_speed = env.root_states[0, 7:9].norm().item()
                    top_tread = staircase[3]
                    highest_treads = {foot: reached_treads.get(foot, 0) for foot in feet}
                    all_feet_reached_top = all(level == top_tread for level in highest_treads.values())
                    summary["staircase"] = {
                        "rise_m": staircase[2],
                        "terrain_aware": options.terrain_aware,
                        "highest_tread_per_foot": highest_treads,
                        "all_feet_reached_top": all_feet_reached_top,
                        "completed": (
                            all_feet_reached_top and not ever_terminated
                            and abs(final_x - goal_x) <= 0.15 and abs(final_y) < 0.3
                            and final_speed <= 0.10
                        ),
                        "goal_x_m": goal_x,
                        "final_xy_m": [final_x, final_y],
                        "final_speed_m_s": final_speed,
                        "nonfoot_contact_substeps": dict(floor_contacts),
                    }
                options.summary_json.parent.mkdir(parents=True, exist_ok=True)
                options.summary_json.write_text(json.dumps(summary, indent=2) + "\n")
                print(f"Saved MPC summary: {options.summary_json.resolve()}")
            if options.trace_json is not None:
                if impulse_task:
                    trace["impulse_windows"] = impulse_windows
                options.trace_json.parent.mkdir(parents=True, exist_ok=True)
                options.trace_json.write_text(json.dumps(trace) + "\n")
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
            force_plot_path = plot_path.with_name(f"{plot_path.stem}_force_vectors.png")
            if not impulse_task:
                figures.append(plot_force_vectors(trace, force_plot_path))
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
