"""Trot with inverse cadence and contact-to-contact swing distance tracking."""

import math

import torch
import torch.nn.functional as F

from gym.envs.go2.go2osc import Go2Osc
from gym.envs.go2.go2_oscillators import desired_force
from gym.utils.sampling import masked_update
from gym.utils.torch_quat import quat_apply


class Go2OscSwing(Go2Osc):
    def _init_buffers(self):
        super()._init_buffers()
        swing = self.cfg.swing
        self.yaw_rate_sigma = getattr(
            self.cfg.reward_settings, "yaw_rate_sigma_rad_s", 0.25
        )
        length_delta = getattr(swing, "length_huber_delta_m", swing.length_tolerance_m)
        self.length_huber_delta = length_delta / swing.length_tolerance_m
        self.swing_tracking_loss_scale = getattr(swing, "tracking_loss_scale", 1.0)

        # Use the same distance command for all four legs.
        self.swing_length_command = torch.zeros_like(self.phase)
        self.proprio_history = self.phase.new_zeros((self.num_envs, 8 * 42))
        self.manual_swing_length = None
        self.swing_start_xy = self.phase.new_zeros((*self.phase.shape, 2))
        self.swing_heading = torch.zeros_like(self.swing_start_xy)
        self.full_swing = torch.zeros_like(self.phase, dtype=torch.bool)
        self.forward_axis = self.phase.new_tensor((1.0, 0.0, 0.0))
        self.trot_offsets = self.phase.new_tensor((0.0, math.pi, math.pi, 0.0))
        self.foot_center_offset = self.phase.new_tensor(swing.foot_center_offset_m)
        self.foot_bottom_offset = self.phase.new_tensor(
            (0.0, 0.0, -swing.foot_radius_m)
        )

        self.in_contact = torch.zeros_like(self.full_swing)
        self.swing_target = torch.zeros_like(self.phase)
        self.air_steps = torch.zeros_like(self.phase, dtype=torch.long)
        self.min_air_steps = math.ceil(
            swing.min_air_time_s * self.cfg.control.decimation / self.dt
        )
        self.timing_centers = self.phase.new_tensor((math.pi, 0.0))
        self.timing_half_window = math.radians(swing.timing_window_deg)
        self.timing_quality = self.phase.new_zeros((*self.phase.shape, 2))
        self.timing_active = torch.zeros_like(self.timing_quality, dtype=torch.bool)
        self.length_cost = torch.zeros_like(self.phase[:, 0])
        self.timing_cost = torch.zeros_like(self.length_cost)
        self.slip_cost = torch.zeros_like(self.length_cost)
        self.contact_cost = torch.zeros_like(self.length_cost)
        self.unloaded_cost = torch.zeros_like(self.length_cost)

    def _resample_commands(self, command_mask):
        self.commands[command_mask] = 0.0

    def _advance_oscillators(self):
        dt = self.dt / self.cfg.control.decimation
        self.phase = (self.phase + math.tau * self.phase_frequency * dt).remainder(
            math.tau
        )

    def _update_oscillator_observations(self):
        self.measured_grf = self._vertical_grndforce()
        self.target_grf = desired_force(self.phase, self.cfg.osc.amplitude)
        self.phase_obs = torch.cat((self.phase.sin(), self.phase.cos()), dim=1)

    def _update_phase_rate(self, reset_mask=None):
        length = self.swing_length_command.clamp_min(self.cfg.swing.length_range_m[0])
        rate = self.cfg.swing.forward_speed_mps / length
        if reset_mask is None:
            self.phase_frequency.copy_(rate)
        else:
            masked_update(self.phase_frequency, rate, reset_mask)

    def _vertical_grndforce(self):
        return super()._vertical_grndforce().clamp_max(3.0)

    def _check_terminations_and_timeouts(self):
        super()._check_terminations_and_timeouts()
        upright_limit = -math.cos(math.radians(self.cfg.env.max_tilt_deg))
        self.terminated |= self.projected_gravity[:, 2] > upright_limit

    def _proprio_frame(self):
        sensor = self.cfg.estimator_sensors
        gyro = self.base_ang_vel
        gravity = self.projected_gravity
        pos = self.dof_pos_obs
        vel = self.dof_vel
        if sensor.add_noise:
            gyro = gyro + torch.randn_like(gyro) * sensor.gyro_noise_std
            gravity = gravity + torch.randn_like(gravity) * sensor.gravity_noise_std
            pos = pos + torch.randn_like(pos) * sensor.joint_pos_noise_std
            vel = vel + torch.randn_like(vel) * sensor.joint_vel_noise_std
        return torch.cat(
            (
                gyro / self.scales["base_ang_vel"],
                gravity,
                pos / self.scales["dof_pos_obs"],
                vel / self.scales["dof_vel"],
                self.dof_pos_target / self.scales["dof_pos_target"],
            ),
            dim=1,
        )

    def _post_decimation_step(self):
        super()._post_decimation_step()
        frame = self._proprio_frame()
        sensor = self.cfg.estimator_sensors
        if sensor.add_noise:
            stale = torch.rand_like(self.phase[:, :1]) < sensor.stale_frame_probability
            frame = torch.where(stale, self.proprio_history[:, :42], frame)
        self.proprio_history = self.proprio_history.roll(42, dims=1)
        self.proprio_history[:, :42] = frame

    def _reset_swing_commands(self, reset_mask):
        if self.manual_swing_length is None:
            sample = torch.empty_like(self.swing_length_command[:, :1]).uniform_(
                *self.cfg.swing.length_range_m
            )
            masked_update(self.swing_length_command, sample, reset_mask)
        else:
            self.swing_length_command.masked_fill_(
                reset_mask[:, None], self.manual_swing_length
            )

    def set_swing_amplitudes(self, *, length):
        """Set one forward swing distance in meters for all feet."""
        lo, hi = self.cfg.swing.length_range_m
        if not lo <= length <= hi:
            raise ValueError(f"Expected swing length between {lo:g} and {hi:g} m")
        self.manual_swing_length = float(length)
        self.swing_length_command.fill_(self.manual_swing_length)
        self._update_phase_rate()

    def _foot_tip_offset(self):
        rotation = self._rigid_body_quat[:, self.feet_indices]
        local_offset = self.foot_center_offset.expand_as(rotation[..., :3])
        center = quat_apply(rotation, local_offset)
        return center + self.foot_bottom_offset

    def _body_heading(self):
        forward = quat_apply(self.base_quat, self.forward_axis.expand(self.num_envs, 3))
        return F.normalize(forward[:, :2], dim=1)

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        trot = (self.phase[:, :1] + self.trot_offsets).remainder(math.tau)
        masked_update(self.phase, trot, reset_mask)
        self.in_contact[reset_mask] = False
        self.full_swing[reset_mask] = False
        self.air_steps[reset_mask] = 0
        self.timing_quality[reset_mask] = 0.0
        self.timing_active[reset_mask] = False

        masked_update(
            self.proprio_history, self._proprio_frame().repeat(1, 8), reset_mask
        )
        self._reset_swing_commands(reset_mask)
        self._update_oscillator_observations()
        self._update_phase_rate(reset_mask)

    def _pre_decimation_step(self):
        super()._pre_decimation_step()
        self.length_cost.zero_()
        self.timing_cost.zero_()
        self.slip_cost.zero_()
        self.contact_cost.zero_()
        self.unloaded_cost.zero_()

    def _post_physics_step(self):
        previous_phase = self.phase
        super()._post_physics_step()
        offset = self._foot_tip_offset()
        tip = self._rigid_body_pos[:, self.feet_indices] + offset
        self._score_swing(tip[..., :2], previous_phase)

        foot_velocity = self._rigid_body_lin_vel[:, self.feet_indices]
        angular_velocity = self._rigid_body_ang_vel[:, self.feet_indices]
        tip_velocity = foot_velocity + torch.cross(angular_velocity, offset, dim=-1)
        cfg = self.cfg.swing
        load = self.measured_grf / cfg.contact_threshold_bw
        loaded = load > 1
        self.unloaded_cost.add_(~loaded.any(dim=1))
        slip = tip_velocity[..., :2].norm(dim=-1) / cfg.slip_speed_m_s
        slip_loss = self._swing_loss(slip)
        self.slip_cost.add_((slip_loss * loaded).mean(dim=1))

        sine = previous_phase.sin()
        contact_strength = load.clamp(0.0, 1.0)
        # Fade the contact objective near transitions where contact is ambiguous.
        mismatch = torch.where(sine >= 0, 1 - contact_strength, contact_strength)
        self.contact_cost.add_((sine.abs() * mismatch).mean(dim=1))

    def _score_swing(self, foot_xy, previous_phase):
        cfg = self.cfg.swing
        # Use hysteresis on vertical load to detect physical liftoff and touchdown.
        contact = torch.where(
            self.in_contact,
            self.measured_grf >= cfg.contact_release_bw,
            self.measured_grf >= cfg.contact_threshold_bw,
        )
        liftoff = self.in_contact & ~contact
        touchdown = ~self.in_contact & contact
        self.in_contact.copy_(contact)

        self.air_steps.masked_fill_(liftoff, 0)
        self.full_swing |= liftoff
        self.air_steps.add_(self.full_swing & ~contact)
        self.swing_start_xy.copy_(
            torch.where(liftoff[..., None], foot_xy, self.swing_start_xy)
        )
        heading = self._body_heading()[:, None, :]
        self.swing_heading.copy_(
            torch.where(liftoff[..., None], heading, self.swing_heading)
        )
        self.swing_target.copy_(
            torch.where(liftoff, self.swing_length_command, self.swing_target)
        )

        scored = touchdown & self.full_swing & (self.air_steps >= self.min_air_steps)
        displacement = ((foot_xy - self.swing_start_xy) * self.swing_heading).sum(
            dim=-1
        )
        error = (displacement - self.swing_target) / cfg.length_tolerance_m
        # Each foot scores about once per cycle; normalize the event cost by cadence.
        period = self.swing_target / cfg.forward_speed_mps
        cost = self._swing_loss(error, self.length_huber_delta) * period / self.dt
        self.length_cost.add_(
            self.swing_tracking_loss_scale * (cost * scored).mean(dim=1)
        )
        self._score_contact_timing(previous_phase, liftoff, scored)
        self.full_swing &= ~touchdown

    def _score_contact_timing(self, previous_phase, liftoff, touchdown):
        # The two clocks are centered on liftoff (pi) and touchdown (0/2pi).
        # Use wrapped phase differences so the touchdown window spans the wrap.
        before = previous_phase.unsqueeze(-1)
        after = self.phase.unsqueeze(-1)
        advance = (after - before).remainder(math.tau)
        width = self.timing_half_window
        until_start = (self.timing_centers - width - before).remainder(math.tau)
        until_end = (self.timing_centers + width - before).remainder(math.tau)
        starts = (until_start > 0) & (until_start <= advance)
        ends = (until_end > 0) & (until_end <= advance)

        self.timing_quality.masked_fill_(starts, 0.0)
        self.timing_active |= starts
        error = (after - self.timing_centers + math.pi).remainder(math.tau) - math.pi
        quality = (1.0 - error.abs() / width).clamp_min(0.0)
        happened = torch.stack((liftoff, touchdown), dim=-1) & self.timing_active
        self.timing_quality.copy_(
            torch.maximum(self.timing_quality, quality * happened)
        )
        # An entirely missed window costs one even when there was no event.
        penalty = (1.0 - self.timing_quality) * (ends & self.timing_active)
        period = self.phase_frequency.reciprocal()
        self.timing_cost.add_((penalty.mean(dim=-1) * period / self.dt).mean(dim=1))
        self.timing_active &= ~ends

    @staticmethod
    def _swing_loss(error, delta=1.0):
        return F.huber_loss(
            error, torch.zeros_like(error), delta=delta, reduction="none"
        )

    def _reward_alive(self):
        # The runner masks this reward on termination and scales it by dt.
        return torch.ones_like(self.length_cost)

    def _reward_lateral_drift(self):
        return -self.base_lin_vel[:, 1].square()

    def _reward_yaw_drift(self):
        normalized_yaw = self.base_ang_vel[:, 2] / self.yaw_rate_sigma
        return torch.expm1(-0.5 * normalized_yaw.square())

    def _reward_swing_length(self):
        return -self.length_cost

    def _reward_swing_timing(self):
        return -self.timing_cost

    def _reward_foot_slip(self):
        return -self.slip_cost / self.cfg.control.decimation

    def _reward_gait_contact(self):
        return -self.contact_cost / self.cfg.control.decimation

    def _reward_all_feet_unloaded(self):
        return -self.unloaded_cost / self.cfg.control.decimation
