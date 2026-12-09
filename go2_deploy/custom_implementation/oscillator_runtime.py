"""Export, check, and deploy the Go2 oscillator policies for this branch."""

import json
import math
import signal
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.deploy_config import DeployConfig
from go2_deploy.policy_bundle import (
    META_FILE,
    _scaling_snapshot,
    load_bundle,
)
from go2_deploy.rl_controller import RLController, resolve_checkpoint, resolve_run_dir
from go2_deploy.state import State
from gym.utils.go2_phase_feedback import (
    GRF_GAIN_HZ_PER_BW,
    MAX_CADENCE_FRACTION,
    stance_phase_rate,
)
from gym.utils.helpers import select_model


# Phase planning

HORIZONTAL_PEAK_BODY_WEIGHTS = 0.05


def forward_force_target(phase, signed_rate):
    """Signed stance waveform; zero during swing or at zero phase rate."""
    return (
        HORIZONTAL_PEAK_BODY_WEIGHTS * signed_rate.sign() * (-phase.sin()).clamp_min(0)
    )


def vertical_support_cost(vertical):
    """Penalize force imbalance and accumulated vertical impulse imbalance."""
    error = vertical.sum(-1) - 1.0
    # 0.20 s of one-body-weight imbalance defines the impulse scale.
    impulse_error = (0.05 * error).cumsum(-1) / 0.20
    return 0.30 * error.square().mean(-1) + 0.30 * impulse_error.square().mean(-1)


class SignedPhaseMPC:
    """Select per-foot signed Hz and one peak vertical force in body weights.

    Horizontal force uses the fixed training waveform, independently of the
    vertical peak. Predicted forces still assume accurate policy tracking.
    """

    def __init__(self, dt=0.02, device="cpu", frequency_hz=2.0):
        if not math.isfinite(frequency_hz) or abs(frequency_hz) > 2.5:
            raise ValueError("Signed frequency must be in [-2.5, 2.5] Hz")
        self.dt = dt
        self.frequency_hz = frequency_hz
        self.current_rate = torch.full((4,), frequency_hz, device=device)
        self.peak_force_command = torch.tensor([math.pi / 4], device=device)
        self.filtered_speed = None
        self.control_steps = 0
        self.update_interval = max(1, round(0.20 / dt))
        self.warmup_steps = max(0, round(1.0 / dt))
        self.prediction_times = torch.arange(1, 9, device=device) * 0.05
        eye = torch.eye(4, device=device)
        self.candidate_offsets = torch.cat(
            (
                torch.zeros(1, 4, device=device),
                0.1 * torch.ones(1, 4, device=device),
                -0.1 * torch.ones(1, 4, device=device),
                0.1 * eye,
                -0.1 * eye,
            )
        )

    def reset(self):
        self.current_rate.fill_(self.frequency_hz)
        self.peak_force_command.fill_(math.pi / 4)
        self.filtered_speed = None
        self.control_steps = 0

    def plan(self, phase, feet, velocity_xy, yaw_rate, target, observed_rate=None):
        state = torch.cat((velocity_xy, yaw_rate.reshape(1)))
        if self.filtered_speed is None:
            self.filtered_speed = state.clone()
        else:
            self.filtered_speed.lerp_(state, self.dt / (0.30 + self.dt))
        self.control_steps += 1
        if (
            self.control_steps <= self.warmup_steps
            or self.control_steps % self.update_interval
        ):
            return self.current_rate.clone()

        current = self.current_rate
        # Explicit reversals let the search cross zero without requiring a
        # long sequence of locally worse incremental choices. Phases never jump.
        reverse_one = current.expand(4, -1).clone()
        reverse_one[torch.arange(4), torch.arange(4)] *= -1
        candidates = torch.cat(
            (
                (current + self.candidate_offsets).clamp(-2.5, 2.5),
                reverse_one,
                -current[None],
                torch.zeros_like(current)[None],
            )
        )
        peaks = (
            self.peak_force_command + current.new_tensor([-0.05, 0, 0.05]) * math.pi / 4
        ).clamp(0.9 * math.pi / 4, 1.1 * math.pi / 4)
        future_phase = phase[None, None, :] + 2 * math.pi * (
            self.prediction_times[None, :, None] * candidates[:, None, :]
        )
        vertical = (-future_phase.sin()).clamp_min(0)[:, None] * peaks[
            None, :, None, None
        ]
        # The fixed horizontal peak is not an MPC decision variable.
        forward = forward_force_target(future_phase, candidates[:, None, :])[
            :, None
        ].expand(-1, len(peaks), -1, -1)
        predicted_x = self.filtered_speed[0] + (9.81 * 0.05 * forward.sum(-1)).cumsum(
            -1
        )
        yaw_moment = -(forward * feet[:, 1]).sum(-1)
        predicted_yaw = self.filtered_speed[2] + (12 * 0.05 * yaw_moment).cumsum(-1)
        # There is no lateral force command; keep lateral drift in the score.
        cost = (predicted_x - target[0]).square().mean(-1)
        cost += 3 * (self.filtered_speed[1] - target[1]).square()
        cost += 0.5 * (predicted_yaw - target[2]).square().mean(-1)
        cost += vertical_support_cost(vertical)
        cost += 0.002 * (candidates - current).square().mean(-1)[:, None]
        cost += 0.01 * (peaks - self.peak_force_command).square()[None]
        best = int(cost.argmin())
        self.current_rate = candidates[best // len(peaks)].clone()
        self.peak_force_command = peaks[best % len(peaks)].reshape(1).clone()
        return self.current_rate.clone()


# Task adapters discovered by the stock deployment loader


def _foot_positions(joint_positions):
    """Go2 foot origins in body frame, FL/FR/RL/RR hip/thigh/calf order."""
    hip, thigh, calf = joint_positions.reshape(4, 3).unbind(dim=-1)
    front = joint_positions.new_tensor([1, 1, -1, -1])
    side = joint_positions.new_tensor([1, -1, 1, -1])
    thigh_to_foot = thigh + calf
    x = 0.1934 * front - 0.213 * (thigh.sin() + thigh_to_foot.sin())
    y_before_hip = 0.0955 * side
    z_before_hip = -0.213 * (thigh.cos() + thigh_to_foot.cos())
    y = 0.0465 * side + y_before_hip * hip.cos() - z_before_hip * hip.sin()
    z = y_before_hip * hip.sin() + z_before_hip * hip.cos()
    return torch.stack((x, y, z), dim=-1)


class _OscillatorExport:
    def prepare_policy_export(self, run_name, checkpoint):
        cfg = oscillator_config(self.task_name)
        path = resolve_checkpoint(self.task_name, run_name, checkpoint)
        actor, iteration = _actor_from_checkpoint(cfg, path)
        return (
            actor,
            cfg,
            _oscillator_metadata(cfg),
            {
                "run_dir": str(path.parent),
                "checkpoint": path.name,
                "iteration": iteration,
            },
        )


class SignedOscillatorConfig(_OscillatorExport, CustomConfig):
    task_name = "go2osc"
    ctrl_freq = 50
    kp = 20.0
    kd = 0.5
    exp_moving_avg = False
    command_limits = {"lin_vel_x": 1.0, "lin_vel_y": 0.3, "yaw_vel": 0.6}
    default_dof_pos = [0.0, 0.66, -1.36] * 4

    # Require verified robot-specific limits and approval before hardware use.
    joint_position_limits = None
    hardware_approved = False
    max_sensor_age_s = 0.1

    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "peak_force_command",
        "phase_obs",
        "phase_frequency",
        "proprio_history",
    ]
    custom_obs_sizes = {
        "phase_obs": 8,
        "phase_frequency": 4,
        "proprio_history": 336,
        "peak_force_command": 1,
    }

    class DeployScaling:
        base_ang_vel = 0.3
        commands = [3.0, 1.0, 3.0]
        dof_pos_obs = [1.0472, 2.53075, 0.94247] * 4
        dof_vel = [2.0, 2.0, 4.0] * 4
        dof_pos_target = [0.2, 0.3, 0.3] * 4

    def get_custom_buffers_dict(self):
        if not getattr(self, "_oscillator_runtime", False):
            raise RuntimeError(
                "Export this task with scripts/export_go2_policy.py first"
            )
        phase = 2 * math.pi * torch.rand(4)
        mpc = SignedPhaseMPC(1 / self.ctrl_freq)
        return {
            "phase": phase,
            "phase_obs": torch.cat((phase.sin(), phase.cos())),
            "phase_frequency": torch.full((4,), 2.0),
            "proprio_history": torch.zeros(336),
            "peak_force_command": mpc.peak_force_command.clone(),
            "last_osc_update_t": None,
            "phase_rate_mpc": mpc,
        }

    @torch.inference_mode()
    def update_custom_buffers(self, controller, t):
        from go2_deploy.utility import deploy_utility

        msg = controller.last_lowstate_msg
        if msg is None or t - controller.last_lowstate_time > self.max_sensor_age_s:
            raise RuntimeError("Missing or stale LowState data")
        last_t = controller.last_osc_update_t
        dt = 0.0 if last_t is None else t - last_t
        if not math.isfinite(t) or not 0.0 <= dt <= 0.1:
            raise ValueError("Invalid oscillator update interval")

        # The MPC target range matches the simulated controller's limits.
        controller.last_command[0].clamp_(-1.0, 1.0)
        controller.last_command[1].clamp_(-0.3, 0.3)
        controller.last_command[2].clamp_(-0.6, 0.6)
        feedback = controller.rl_controller.last_grf.clamp(0.0, 1.0)
        velocity = controller.rl_controller.last_velocity
        if not torch.isfinite(torch.cat((feedback, velocity))).all():
            raise RuntimeError("Nonfinite policy state estimate")

        phase = controller.phase
        mpc = controller.phase_rate_mpc
        substeps = max(1, math.ceil(dt / 0.005))
        for _ in range(substeps):
            actual_rate = mpc.current_rate
            phase = (phase + 2 * math.pi * actual_rate * dt / substeps).remainder(
                2 * math.pi
            )

        observed_rate = mpc.current_rate
        joint_pos = (
            deploy_utility._get_obs_dof_pos_obs(controller, msg)
            + controller.cfg.default_dof_pos
        )
        yaw_rate = deploy_utility._get_obs_base_ang_vel(controller, msg)[2]
        chosen = mpc.plan(
            phase,
            _foot_positions(joint_pos),
            velocity,
            yaw_rate,
            controller.last_command,
            observed_rate,
        )
        controller.phase = phase
        controller.phase_obs = torch.cat((phase.sin(), phase.cos()))
        controller.phase_frequency = chosen.clone()
        controller.peak_force_command = mpc.peak_force_command.clone()
        controller.last_osc_update_t = t

        frame = torch.cat(
            (
                deploy_utility._get_obs_base_ang_vel(controller, msg)
                / self.DeployScaling.base_ang_vel,
                deploy_utility._get_obs_projected_gravity(controller, msg),
                deploy_utility._get_obs_dof_pos_obs(controller, msg)
                / torch.as_tensor(self.DeployScaling.dof_pos_obs),
                deploy_utility._get_obs_dof_vel(controller, msg)
                / torch.as_tensor(self.DeployScaling.dof_vel),
                deploy_utility._get_obs_dof_pos_target(controller, msg)
                / torch.as_tensor(self.DeployScaling.dof_pos_target),
            )
        )
        controller.proprio_history = controller.proprio_history.roll(42)
        controller.proprio_history[:42] = frame
        if last_t is None:
            controller.proprio_history = frame.repeat(8)

    def get_custom_obs_pieces(self):
        return {
            "phase_obs": lambda controller, _: controller.phase_obs,
            "phase_frequency": lambda controller, _: controller.phase_frequency,
            "proprio_history": lambda controller, _: controller.proprio_history,
            "peak_force_command": lambda controller, _: controller.peak_force_command,
        }

    def validate_hardware(self, cfg):
        if (cfg.ctrl_freq, cfg.kp, cfg.kd, cfg.exp_moving_avg) != (
            self.ctrl_freq,
            self.kp,
            self.kd,
            self.exp_moving_avg,
        ) or cfg.command_limits != self.command_limits:
            raise RuntimeError("Deployment settings do not match Go2Osc training")
        if not self.hardware_approved:
            raise RuntimeError("Hardware configuration not approved")
        if self.joint_position_limits is None:
            raise RuntimeError("Robot-specific joint limits are required")
        lower, upper = map(torch.as_tensor, self.joint_position_limits)
        if any(limit.shape != (12,) for limit in (lower, upper)):
            raise ValueError("Expected 12 lower and upper joint limits")
        if (
            not torch.isfinite(torch.cat((lower, upper))).all()
            or not (lower < upper).all()
        ):
            raise ValueError("Invalid joint position limits")

    def validate_action(self, controller, action):
        if action.shape != (12,) or not torch.isfinite(action).all():
            raise ValueError("Invalid Go2Osc actor output")
        lower, upper = map(torch.as_tensor, self.joint_position_limits)
        target = controller.cfg.default_dof_pos + action
        if not ((target >= lower) & (target <= upper)).all():
            raise ValueError("Go2Osc joint target outside approved limits")


class SwingOscillatorConfig(_OscillatorExport, CustomConfig):
    task_name = "go2osc_swing"
    ctrl_freq = 50
    kp = 20.0
    kd = 0.5
    exp_moving_avg = False
    default_dof_pos = [0.0, 0.66, -1.36] * 4
    command_limits = {"lin_vel_x": 0.0, "lin_vel_y": 0.0, "yaw_vel": 0.0}
    forward_speed_mps = 0.4
    swing_length_m = 0.20

    @property
    def phase_frequency(self):
        return self.forward_speed_mps / self.swing_length_m

    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "phase_obs",
        "phase_frequency",
        "proprio_history",
        "swing_length_command",
    ]
    custom_obs_sizes = {
        "phase_obs": 8,
        "phase_frequency": 4,
        "proprio_history": 336,
        "swing_length_command": 4,
    }

    class DeployScaling:
        base_ang_vel = 0.3
        dof_pos_obs = [1.0472, 2.53075, 0.94247] * 4
        dof_vel = [2.0, 2.0, 4.0] * 4
        dof_pos_target = [0.2, 0.3, 0.3] * 4
        swing_length_command = 0.20

    def get_custom_buffers_dict(self):
        if not getattr(self, "_oscillator_runtime", False):
            raise RuntimeError(
                "Export this task with scripts/export_go2_policy.py first"
            )
        phase = torch.tensor([0.0, math.pi, math.pi, 0.0])
        return {
            "phase": phase,
            "phase_obs": torch.cat((phase.sin(), phase.cos())),
            "phase_frequency": torch.full_like(phase, self.phase_frequency),
            "proprio_history": torch.zeros(336),
            "last_osc_update_t": None,
        }

    @torch.inference_mode()
    def update_custom_buffers(self, controller, t):
        from go2_deploy.utility import deploy_utility

        last_t = controller.last_osc_update_t
        dt = 0.0 if last_t is None else t - last_t
        if not math.isfinite(t) or not 0.0 <= dt <= 0.1:
            raise ValueError("Invalid swing oscillator update interval")

        phase = (
            controller.phase + math.tau * controller.phase_frequency * dt
        ).remainder(math.tau)
        controller.phase = phase
        controller.phase_obs = torch.cat((phase.sin(), phase.cos()))
        load = (
            torch.zeros_like(phase)
            if last_t is None
            else controller.rl_controller.last_grf
        )
        controller.phase_frequency = stance_phase_rate(
            phase, controller.cfg.phase_frequency, load
        )
        controller.last_osc_update_t = t

        msg = controller.last_lowstate_msg
        scales = controller.cfg.DeployScaling
        frame = torch.cat(
            (
                deploy_utility._get_obs_base_ang_vel(controller, msg)
                / scales.base_ang_vel,
                deploy_utility._get_obs_projected_gravity(controller, msg),
                deploy_utility._get_obs_dof_pos_obs(controller, msg)
                / torch.as_tensor(scales.dof_pos_obs),
                deploy_utility._get_obs_dof_vel(controller, msg)
                / torch.as_tensor(scales.dof_vel),
                deploy_utility._get_obs_dof_pos_target(controller, msg)
                / torch.as_tensor(scales.dof_pos_target),
            )
        )
        if last_t is None:
            controller.proprio_history = frame.repeat(8)
        else:
            controller.proprio_history = controller.proprio_history.roll(42)
            controller.proprio_history[:42] = frame

    def get_custom_obs_pieces(self):
        return {
            "phase_obs": lambda c, _: c.phase_obs,
            "phase_frequency": lambda c, _: c.phase_frequency,
            "proprio_history": lambda c, _: c.proprio_history,
            "swing_length_command": lambda c, _: c.phase.new_full(
                (4,), self.swing_length_m
            ),
        }


_TASK_CONFIGS = {
    SwingOscillatorConfig.task_name: SwingOscillatorConfig,
    SignedOscillatorConfig.task_name: SignedOscillatorConfig,
}
TASKS = tuple(_TASK_CONFIGS)


# Checkpoint export and loading


def oscillator_config(task):
    if task not in TASKS:
        raise ValueError(f"Unsupported oscillator task: {task}")
    impl = _TASK_CONFIGS[task]()
    cfg = DeployConfig(impl)
    cfg.ctrl_freq = impl.ctrl_freq
    cfg.kp, cfg.kd = impl.kp, impl.kd
    cfg.exp_moving_avg = impl.exp_moving_avg
    cfg.phase_frequency = getattr(impl, "phase_frequency", 2.0)
    cfg.command_limits = dict(impl.command_limits)
    cfg.validate()
    return cfg


def mlp(*sizes):
    layers = []
    for index, (inputs, outputs) in enumerate(zip(sizes, sizes[1:])):
        if index:
            layers.append(nn.ELU())
        layers.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*layers)


class OscillatorActor(nn.Module):
    """Inference architecture for the 391/398-input unnormalized checkpoints."""

    def __init__(self, n):
        super().__init__()
        self.num_obs = n
        self.num_actions = 12
        self.NN = mlp(n + 6, 256, 256, 128, 12)
        self.velocity_estimator = mlp(n, 128, 64, 2)
        self.grf_estimator = mlp(n, 128, 64, 4)

    def estimate(self, obs):
        return self.velocity_estimator(obs), F.softplus(self.grf_estimator(obs))

    def forward(self, obs):
        velocity, grf = self.estimate(obs)
        return self.NN(torch.cat((obs, velocity, grf), dim=-1))


def _oscillator_metadata(cfg):
    meta = {
        "ctrl_freq": cfg.ctrl_freq,
        "phase_frequency": cfg.phase_frequency,
        "exp_moving_avg": cfg.exp_moving_avg,
        "has_state_estimator": True,
    }
    if cfg.task_name == "go2osc_swing":
        meta["phase_feedback"] = {
            "gain_hz_per_bw": GRF_GAIN_HZ_PER_BW,
            "max_cadence_fraction": MAX_CADENCE_FRACTION,
        }
    return meta


def bundle_fields(cfg):
    return {
        "task_name": cfg.task_name,
        "obs_vector": cfg.obs_vector,
        "obs_sizes": {name: cfg.obs_sizes[name] for name in cfg.obs_vector},
        "scaling": _scaling_snapshot(cfg),
        "default_dof_pos": cfg.default_dof_pos.tolist(),
        "kp": cfg.kp,
        "kd": cfg.kd,
        "command_limits": cfg.command_limits,
        "num_obs": cfg.obs_dim(),
        "num_actions": 12,
        **_oscillator_metadata(cfg),
    }


def _actor_from_checkpoint(cfg, checkpoint):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    weights = dict(state["actor_state_dict"])
    weights.pop("std", None)
    actor = OscillatorActor(cfg.obs_dim()).eval()
    actor.load_state_dict(weights)
    return actor, state.get("iter")


def load_oscillator_bundle(path):
    path = Path(path)
    meta = json.loads((path / META_FILE).read_text())
    cfg = oscillator_config(meta["task_name"])
    for key, expected in bundle_fields(cfg).items():
        if meta.get(key) != expected:
            raise ValueError(
                f"Bundle {key} does not match {cfg.task_name}: "
                f"expected {expected!r}, got {meta.get(key)!r}. "
                "Re-export with scripts/export_go2_policy.py."
            )
    # The stock loader verifies the hash and accepts the twelve-action forward
    # method. The estimator is a separate TorchScript method.
    policy, _ = load_bundle(path, cfg.custom_impl)
    with torch.no_grad():
        velocity, grf = policy.estimate(torch.zeros(cfg.obs_dim()))
    if velocity.shape != (2,) or grf.shape != (4,):
        raise ValueError("Invalid oscillator state estimator output")
    cfg.bundle_meta = meta
    return policy, cfg


# Runtime


class OscillatorRLController(RLController):
    def __init__(self, cfg, policy):
        super().__init__(cfg, policy)
        self.last_velocity = torch.zeros(2)
        self.last_grf = torch.zeros(4)

    @torch.no_grad()
    def act(self, obs_vector):
        action = super().act(obs_vector)
        velocity, grf = self.policy.estimate(obs_vector)
        if not torch.isfinite(torch.cat((velocity, grf))).all():
            raise RuntimeError("Nonfinite policy state estimate")
        self.last_velocity, self.last_grf = velocity, grf
        return action


def controller_class():
    # Loading/exporting a bundle does not require the hardware SDK.
    from go2_deploy.main_controller import MainController

    class OscillatorController(MainController):
        def __init__(self, cfg, rl_controller, run_dir=None):
            self.last_lowstate_time = None
            cfg.custom_impl._oscillator_runtime = True
            super().__init__(cfg, rl_controller, run_dir=run_dir)

        def _on_lowstate_msg(self, msg):
            now = time.monotonic()
            with self.last_lowstate_msg_lock:
                self.last_lowstate_msg = msg
                self.last_lowstate_time = now
                self.remote_controller.parse(msg.wireless_remote)
            self.rc_handler._process_input()
            self.csv_logger.log_lowstate(now, msg, self.remote_controller)
            self.lowstate_obs_count += 1

        def _process_custom_buffers(self, t):
            with self.last_lowstate_msg_lock:
                now = time.monotonic()
                if (
                    self.last_lowstate_time is None
                    or now - self.last_lowstate_time > 0.1
                ):
                    raise RuntimeError("Missing or stale LowState data")
                with self.last_command_lock:
                    self.last_command = torch.tensor(
                        [
                            self.remote_controller.lin_vel_x,
                            self.remote_controller.lin_vel_y,
                            self.remote_controller.yaw_vel,
                        ]
                    )
                super()._process_custom_buffers(now)

        def _act(self, obs):
            action = super()._act(obs)
            if action.shape != (12,) or not torch.isfinite(action).all():
                raise RuntimeError("Invalid policy action")
            validate = getattr(self.cfg.custom_impl, "validate_action", None)
            if self._state == State.CUSTOM_CTRL and validate is not None:
                validate(self, action)
            return action

        def _control_loop(self):
            if self._estop_flag or self._state not in (
                State.INTERMEDIATE,
                State.CUSTOM_CTRL,
            ):
                return
            try:
                super()._control_loop()
            except Exception as exc:
                print(f"Control error: {exc}")
                self.request_emergency_stop()

        def _create_lowcmd_thread(self):
            self.last_osc_update_t = None
            super()._create_lowcmd_thread()

    return OscillatorController


def select_oscillator_task(requested_task=None, bundle=None):
    """Select a custom runtime without changing how stock bundles are loaded."""
    branch_tasks = {"go2osc_swing", "go2osc_impulse"}
    if bundle is None:
        return requested_task if requested_task in branch_tasks else None

    path = Path(bundle) / META_FILE
    if not path.is_file():
        return None  # Let the stock loader report a missing bundle.
    meta = json.loads(path.read_text())
    task = meta.get("task_name")
    if task not in branch_tasks and not (
        task == "go2osc" and meta.get("has_state_estimator") is True
    ):
        return None
    if requested_task is not None and requested_task != task:
        raise ValueError(f"Bundle is for {task!r}, not {requested_task!r}")
    return task


def _deployment_policy(bundle, task):
    if bundle is not None:
        policy, cfg = load_oscillator_bundle(bundle)
        if task is not None and cfg.task_name != task:
            raise ValueError(f"Bundle is for {cfg.task_name!r}, not {task!r}")
        return policy, cfg, str(bundle)

    cfg = oscillator_config(task)
    run = resolve_run_dir(task)
    checkpoint = run / select_model(str(run), -1)
    policy, _ = _actor_from_checkpoint(cfg, checkpoint)
    cfg.bundle_meta = bundle_fields(cfg)
    return policy, cfg, str(checkpoint)


def deploy(interface, bundle=None, *, task=None):
    policy, cfg, source = _deployment_policy(bundle, task)
    validate = getattr(cfg.custom_impl, "validate_hardware", None)
    if validate is not None:
        validate(cfg)
    rl = OscillatorRLController(cfg, policy)

    from unitree_sdk2py.core import channel
    from go2_deploy.keyboard_handler import KeyboardHandler
    from go2_deploy.utility.csv_logger import new_run_dir
    from go2_deploy.utility.terminal_log import TerminalLog

    run_dir = new_run_dir()
    terminal_log = TerminalLog(run_dir)
    print(
        f"Using oscillator runtime for {cfg.task_name} at {cfg.ctrl_freq} Hz: {source}"
    )
    channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace(
        "<Verbosity>config</Verbosity>", "<Verbosity>none</Verbosity>"
    )
    controller_type = controller_class()
    channel.ChannelFactoryInitialize(0, interface)
    controller = controller_type(cfg, rl, run_dir=run_dir)
    terminal_log.state = lambda: controller._state.name

    def request_shutdown(signum, frame):
        controller.request_shutdown()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, request_shutdown)
    KeyboardHandler(controller)
    while not controller.shut_down:
        time.sleep(0.2)
    terminal_log.record_exit("stopped")
