"""Play back a policy trained with a supported Q2 physics backend.

Usage:
    uv run scripts/play.py --task pendulum
    uv run scripts/play.py --task mini_cheetah --num_envs 8
    uv run scripts/play.py --task mini_cheetah --load_run May08_12-34-56_ \
                           --checkpoint 1500

Supports MuJoCo CPU/Warp and optional VSim checkpoints.
"""

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
from pathlib import Path
import random

import torch

from gym.utils.helpers import set_seed
from gym.utils.task_registry import task_registry


def get_play_args(argv=None):
    parser = argparse.ArgumentParser(description="Play a policy trained with Q2")
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Checkpoint root under logs/ (default: task config value)",
    )
    parser.add_argument(
        "--load_run",
        type=str,
        default=None,
        help="Run directory name under logs/<experiment_name>/ (default: latest)",
    )
    parser.add_argument(
        "--checkpoint",
        type=int,
        default=-1,
        help="Model iteration index (default: latest)",
    )
    parser.add_argument(
        "--original_cfg",
        action="store_true",
        help="Load environment and runner configs saved with the selected run.",
    )
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument(
        "--gait", choices=("trot", "walk", "pace", "bound", "pronk"),
        default=None,
        help="Enable the Go2Osc phase-rate gait wrapper (playback only)",
    )
    parser.add_argument(
        "--gait_frequency", type=float, default=2.0,
        help="Target gait frequency in Hz, 1.5–2.5 (requires --gait)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="mujoco",
        choices=["mujoco", "vsim"],
        help="Physics backend (vsim is CUDA-only; start via "
        "`uv run --env-file .env.vsim ...`)",
    )
    parser.add_argument(
        "--viewer_ui",
        action="store_true",
        default=False,
        help="show the MuJoCo viewer's side panels (hidden by default: their "
        "shortcuts bind most letters to visualisation toggles, which fire "
        "alongside keyboard teleop)",
    )
    parser.add_argument(
        "--keyboard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keyboard teleop in the MuJoCo viewer (see "
        "gym/utils/interfaces/MujocoKeyboardInterface.py for key bindings). "
        "Use --no-keyboard to disable.",
    )
    parser.add_argument(
        "--velocity", nargs=3, type=float, metavar=("VX", "VY", "YAW"),
        help="Initial forward/lateral speed and yaw rate for Go2 load tasks",
    )
    parser.add_argument(
        "--phase-offsets", nargs=4, type=float, metavar="DEG",
        help="Go2 load task phase offsets in degrees, FL FR RL RR",
    )
    parser.add_argument(
        "--peak-loads", nargs=4, type=float, metavar="BW",
        help="Go2 load task peak forces in body weights, FL FR RL RR",
    )
    parser.add_argument(
        "--cadence-hz", type=float,
        help="Go2 load task common gait frequency in Hz (default: 1.2)",
    )
    parser.add_argument(
        "--leg-impulses", nargs=4, type=float, metavar=("FL", "FR", "RL", "RR"),
        help="Fixed fore-aft impulses per scheduled stance in BW·s",
    )
    plot_options = parser.add_mutually_exclusive_group()
    plot_options.add_argument(
        "--contact-plots", type=Path, metavar="DIR",
        help="Override the Go2 contact-impulse plot directory under logs/contact_plots",
    )
    plot_options.add_argument(
        "--no-plots", action="store_true",
        help="Skip the default Go2 contact-impulse plots",
    )
    parser.add_argument("--steps", type=int, help="Limit the number of playback control steps")
    parser.add_argument(
        "--load-trace", type=Path,
        help="Write per-step Go2 hip and foot loads for environment 0 as JSON lines",
    )
    return parser.parse_args(argv)


def _supports_contact_plots(args):
    return (
        args.task == "go2osc_contact_impulse"
        and args.backend == "mujoco"
        and torch.device(args.device).type == "cpu"
    )


def setup(args, *, staircase=None):
    # Register tasks (imports the task classes).
    import gym.envs  # noqa: F401

    load_task = args.task in {"go2hipload", "go2footload"}
    leg_impulses = getattr(args, "leg_impulses", None)
    if leg_impulses is not None and args.task != "go2osc_contact_impulse":
        raise ValueError("--leg-impulses requires go2osc_contact_impulse")
    if (
        getattr(args, "contact_plots", None) is not None
        and not _supports_contact_plots(args)
    ):
        raise ValueError("--contact-plots requires go2osc_contact_impulse and MuJoCo CPU")
    if not load_task and any(
        getattr(args, key, None) is not None for key in ("velocity", "phase_offsets", "peak_loads", "cadence_hz", "load_trace")
    ):
        raise ValueError("Load commands and load traces require a Go2 load task")

    if args.gait is None and args.gait_frequency != 2.0:
        raise ValueError("--gait_frequency requires --gait")

    env_cfg, train_cfg = task_registry.get_cfgs(
        args.task,
        original_cfg=args.original_cfg,
        experiment_name=args.experiment_name,
        load_run=args.load_run,
    )

    # Play-time overrides — small batch, long episodes, no pushes.
    if staircase is not None:
        if args.backend != "mujoco" or env_cfg.terrain.mesh_type != "plane":
            raise ValueError("Stair playback requires MuJoCo with a ground plane")
        env_cfg.terrain.playback_staircase = staircase
    env_cfg.env.num_envs = args.num_envs
    env_cfg.env.episode_length_s = 50
    if hasattr(env_cfg, "commands"):
        env_cfg.commands.resampling_time = 9999
    if hasattr(env_cfg, "push_robots"):
        env_cfg.push_robots.toggle = False
    if hasattr(env_cfg, "estimator_sensors"):
        env_cfg.estimator_sensors.add_noise = False
    env_cfg.init_state.reset_mode = "reset_to_basic"
    if hasattr(env_cfg, "viewer"):
        env_cfg.viewer.show_ui = args.viewer_ui

    if args.seed is not None:
        env_cfg.seed = args.seed
        train_cfg.seed = args.seed
    else:
        env_cfg.seed = random.randint(0, 10000)
        train_cfg.seed = env_cfg.seed

    train_cfg.runner.device = args.device
    train_cfg.runner.resume = True
    if args.experiment_name is not None:
        train_cfg.runner.experiment_name = args.experiment_name
    if args.load_run is not None:
        train_cfg.runner.load_run = args.load_run
    train_cfg.runner.checkpoint = args.checkpoint
    train_cfg.logging.enable_local_saving = False

    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    task_registry.set_log_dir_name(train_cfg)
    set_seed(env_cfg.seed)

    env = task_registry.make_env(
        args.task,
        env_cfg,
        device=args.device,
        headless=args.headless,
        backend=args.backend,
    )

    if args.gait is not None:
        if args.task != "go2osc":
            raise ValueError("The gait wrapper is only available for go2osc")
        from gym.envs.go2.gait_phase_controller import GaitPhaseController

        env.gait_phase_controller = GaitPhaseController(
            env, gait=args.gait, frequency_hz=args.gait_frequency
        )
        env._update_oscillator_observations()

    if load_task:
        from math import radians

        velocity = getattr(args, "velocity", None) or (0.0, 0.0, 0.0)
        offsets = getattr(args, "phase_offsets", None) or (0.0, 180.0, 270.0, 90.0)
        peaks = getattr(args, "peak_loads", None) or (env_cfg.osc.amplitude,) * 4
        env.set_motion_commands(
            velocity, [radians(deg) for deg in offsets], peaks,
            cadence_hz=getattr(args, "cadence_hz", None),
        )
        env.reset()

    if leg_impulses is not None:
        env.set_leg_impulses(leg_impulses)

    runner = task_registry.make_alg_runner(env, train_cfg)
    runner.switch_to_eval()
    return env, runner


def play(env, runner, *, steps=None, load_trace=None, contact_plots=None):
    n_steps = 10 * int(env.max_episode_length) if steps is None else steps
    if n_steps < 1:
        raise ValueError("Playback steps must be positive")
    if load_trace is not None:
        load_trace.parent.mkdir(parents=True, exist_ok=True)
    load_task = hasattr(env, "set_motion_commands")
    reset_episodes = load_task or hasattr(env, "set_leg_impulses")
    plots = nullcontext()
    if contact_plots is not None:
        from gym.envs.go2.contact_plots import ContactPlots

        plots = ContactPlots(env, contact_plots)

    trace = load_trace.open("w") if load_trace is not None else nullcontext()
    with plots, trace as output:
        for step in range(n_steps):
            runner.set_actions(
                runner.actor_cfg["actions"],
                runner.get_inference_actions(),
                runner.actor_cfg["disable_actions"],
            )
            env.step()
            if output is not None:
                record = {
                    "time_s": (step + 1) * env.dt,
                    "hip_load_bw": env.hip_reaction_load[0].tolist(),
                    "foot_load_bw": env.foot_contact_load[0].tolist(),
                    "target_load_bw": env.reward_target_grf[0].tolist(),
                    "cadence_hz": env.gait_phase_controller.frequency[0, 0].item(),
                    "desired_cadence_hz": env.gait_phase_controller.desired_frequency[0, 0].item(),
                    "phase_rate_hz": env.phase_frequency[0].tolist(),
                    "velocity_command": env.commands[0].tolist(),
                    "actual_velocity": [
                        *env.base_lin_vel[0, :2].tolist(), env.base_ang_vel[0, 2].item(),
                    ],
                    "terminated": bool(env.terminated[0]),
                    "timed_out": bool(env.timed_out[0]),
                }
                output.write(json.dumps(record) + "\n")
            if reset_episodes and (env.terminated | env.timed_out).any():
                runner.reset_envs()
            env.check_exit()


def install_gait_keyboard(env):
    """Extend the viewer callback with gait and frequency controls."""
    controller = env.gait_phase_controller
    previous_callback = getattr(env._backend, "_viewer_key_callback", None)
    gait_keys = {
        ord("1"): "trot", ord("2"): "walk", ord("3"): "pace",
        ord("4"): "bound", ord("5"): "pronk",
    }

    def on_key(keycode):
        if keycode in gait_keys:
            controller.set_gait(gait_keys[keycode])
        elif keycode == ord("["):
            controller.set_frequency(max(1.5, round(controller.frequency_hz - 0.1, 2)))
        elif keycode == ord("]"):
            controller.set_frequency(min(2.5, round(controller.frequency_hz + 0.1, 2)))
        elif previous_callback is not None:
            previous_callback(keycode)
            return
        else:
            return
        env._update_oscillator_observations()
        print(f"Gait: {controller.gait}; target frequency: {controller.frequency_hz:.1f} Hz")

    env._backend._viewer_key_callback = on_key
    print("Gait wrapper: 1=trot, 2=walk, 3=pace, 4=bound, 5=pronk; [ / ] changes frequency by 0.1 Hz")


if __name__ == "__main__":
    args = get_play_args()
    with torch.no_grad():
        env, runner = setup(args)
        # The MuJoCo warp (GPU) backend is headless-only: render() is a no-op and
        # it has no passive viewer, so nothing draws.  Point the user at cpu.
        if (
            args.backend == "mujoco"
            and not args.headless
            and not hasattr(env._backend, "_viewer_overlay_fn")
        ):
            print(
                "WARNING: the MuJoCo warp (GPU) backend has no interactive viewer "
                "— nothing will render. Use --device cpu for playback."
            )
        if args.keyboard and hasattr(env, "commands") and not args.headless:
            # Each viewer has its own input model: MuJoCo dispatches key
            # events via a callback, vlearn polls key state per frame.
            if args.backend == "vsim":
                from gym.utils.interfaces.VsimKeyboardInterface import (
                    VsimKeyboardInterface,
                )

                VsimKeyboardInterface(env)
            else:
                from gym.utils.interfaces.MujocoKeyboardInterface import (
                    MujocoKeyboardInterface,
                )

                MujocoKeyboardInterface(env)
        if args.keyboard and args.gait is not None and not args.headless:
            if args.backend != "mujoco":
                raise ValueError("Gait keyboard controls currently require the MuJoCo viewer")
            install_gait_keyboard(env)
        if hasattr(env, "commands") and not args.headless:
            # Same indicators, different drawing primitives per viewer.
            if args.backend == "vsim":
                from gym.utils.interfaces.VsimCommandVisualizer import (
                    VsimCommandVisualizer,
                )

                VsimCommandVisualizer(env)
            else:
                from gym.utils.interfaces.CommandVisualizer import CommandVisualizer

                CommandVisualizer(env)
        contact_plots = args.contact_plots
        if contact_plots is None and not args.no_plots and _supports_contact_plots(args):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            run_name = Path(args.load_run).name if args.load_run else "latest"
            contact_plots = Path("logs/contact_plots") / f"{run_name}_{stamp}"

        try:
            play(
                env, runner, steps=args.steps, load_trace=args.load_trace,
                contact_plots=contact_plots,
            )
        finally:
            env._backend.close()
