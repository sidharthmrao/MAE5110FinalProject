"""Oscillator task with privileged labels for an onboard state estimator."""

import math

import torch
import torch.nn.functional as F

from gym.envs.go2.go2osc import Go2Osc
from gym.utils.sampling import masked_update


class Go2OscEst(Go2Osc):
    action_limit = 2.0  # normalized; only applied when configured
    # These are all available from joints, commanded joint targets, and IMU.
    sensor_names = (
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
    )
    frame_size = 42
    history_frames = 5

    def _init_buffers(self):
        super()._init_buffers()
        self.raw_joint_action = torch.zeros_like(self.dof_pos_target)
        self.estimator_history = torch.zeros(
            self.num_envs,
            self.frame_size * self.history_frames,
            device=self.device,
        )

    def set_state(self, name, value):
        if name == "dof_pos_target":
            self.raw_joint_action = value.clone()
            limit = getattr(self.cfg.control, "action_limit", None)
            if limit is not None:
                value = value.clamp(-limit, limit)
        super().set_state(name, value)

    @property
    def estimator_targets(self):
        """Simulation labels; never included in the actor observation."""
        return torch.cat((self.measured_grf, self.base_lin_vel[:, :2]), dim=1)

    def _sensor_frame(self):
        frame = self.get_states(self.sensor_names)
        if frame.shape[1] != self.frame_size:
            raise ValueError("Go2 oscillator estimator frame size changed")
        return frame

    def _post_decimation_step(self):
        super()._post_decimation_step()
        self.estimator_history = torch.roll(
            self.estimator_history, -self.frame_size, dims=1
        )
        self.estimator_history[:, -self.frame_size :] = self._sensor_frame()

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        self.raw_joint_action[reset_mask] = 0.0
        # Feasible phase patterns: wave, trot, pace, and bound (FL, FR, RL, RR).
        patterns = torch.tensor(
            [
                [0.0, 0.25, 0.5, 0.75],
                [0.0, 0.5, 0.5, 0.0],
                [0.0, 0.5, 0.0, 0.5],
                [0.0, 0.0, 0.5, 0.5],
            ],
            device=self.device,
        )
        pattern_indices = torch.randint(4, (self.num_envs,), device=self.device)
        cycle = torch.rand(self.num_envs, 1, device=self.device)
        jitter = self.cfg.osc.phase_jitter_cycles * (
            2 * torch.rand(self.num_envs, 4, device=self.device) - 1
        )
        phases = 2 * math.pi * (cycle + patterns[pattern_indices] + jitter)
        masked_update(self.phase, phases.remainder(2 * math.pi), reset_mask)
        self._update_oscillator_observations()

        frame = self._sensor_frame()
        repeated = frame.repeat(1, self.history_frames)
        masked_update(self.estimator_history, repeated, reset_mask)

    def _resample_frequency(self, resample_mask):
        if self.cfg.osc.randomize_frequency:
            low, high = self.cfg.osc.frequency_range
            moving_low = max(low, 0.5)
            common = moving_low + (high - moving_low) * torch.rand(
                self.num_envs, 1, device=self.device
            )
            jitter = self.cfg.osc.frequency_jitter_hz * (
                2 * torch.rand(self.num_envs, 4, device=self.device) - 1
            )
            jitter -= jitter.mean(dim=1, keepdim=True)
            frequencies = (common + jitter).clamp(moving_low, high)
            standing = torch.rand(self.num_envs, 1, device=self.device) < (
                self.cfg.osc.zero_frequency_fraction
            )
            frequencies.masked_fill_(standing, 0.0)
        else:
            frequencies = torch.full_like(self.phase_frequency, self.cfg.osc.frequency)
        masked_update(self.phase_frequency, frequencies, resample_mask)
        if getattr(self.cfg.commands, "resample_on_frequency_change", False):
            self._resample_commands(resample_mask)
        else:
            self._limit_velocity_commands(resample_mask)

    def _resample_commands(self, command_mask):
        super()._resample_commands(command_mask)
        self._limit_velocity_commands(command_mask)

    def _limit_velocity_commands(self, mask):
        # Avoid asking for substantial forward speed at a nearly stopped gait.
        lowest_rate = self.phase_frequency.min(dim=1).values
        speed_limit = (0.2 + 0.4 * lowest_rate).clamp(max=1.0)
        speed_limit = torch.where(lowest_rate == 0, 0.0, speed_limit)
        self.commands[mask, 0] = torch.minimum(
            self.commands[mask, 0], speed_limit[mask]
        )

    def _target_grf(self):
        stance = torch.relu(-torch.sin(self.phase))
        support = stance.sum(dim=1, keepdim=True)
        moving_target = stance / support.clamp_min(1e-6)
        moving_target = torch.where(
            support > 1e-6, moving_target, torch.full_like(stance, 0.25)
        )
        standing = (self.phase_frequency == 0).all(dim=1, keepdim=True)
        return torch.where(standing, torch.full_like(stance, 0.25), moving_target)

    def _reward_phase_force_tracking(self):
        error = (self.measured_grf.clamp(0, 2) - self._target_grf()) / 0.25
        return -F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean(
            dim=1
        )

    def _target_foot_clearance(self):
        # Positive sine is swing; all four feet stay down at 0 Hz.
        target = self.cfg.osc.swing_clearance_m * torch.sin(self.phase).clamp_min(0)
        standing = (self.phase_frequency == 0).all(dim=1, keepdim=True)
        return torch.where(standing, torch.zeros_like(target), target)

    def _reward_foot_clearance_tracking(self):
        # Feet are 22 mm radius spheres on the current flat ground plane.
        foot_center_z = self._rigid_body_pos[:, self.feet_indices, 2]
        clearance = (foot_center_z - self.cfg.osc.foot_radius_m).clamp_min(0)
        error = (clearance - self._target_foot_clearance()) / (
            self.cfg.osc.swing_clearance_m
        )
        return -F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean(
            dim=1
        )

    def _reward_excess_joint_action(self):
        excess = (self.raw_joint_action.abs() - 1.5).clamp_min(0.0)
        return -excess.square().mean(dim=1)
