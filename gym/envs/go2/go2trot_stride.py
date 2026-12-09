import math

import torch

from gym.envs.go2.go2trot import Go2Trot
from gym.utils.sampling import masked_update, torch_rand_float


class Go2TrotStride(Go2Trot):
    """Phase-locked trot with velocity, swing-distance, and learned cadence control."""

    def _init_buffers(self):
        super()._init_buffers()
        legs = (self.num_envs, len(self.feet_indices))
        self.step_lengths = torch.zeros(legs, device=self.device)
        self.cadence_action = torch.zeros_like(self.phase_frequency)
        self.playback_commands = False
        self._nominal_foot_xy = torch.tensor(
            self.cfg.commands.nominal_foot_xy, device=self.device
        )

        self._in_contact = torch.zeros(legs, dtype=torch.bool, device=self.device)
        self._swing_active = torch.zeros_like(self._in_contact)
        self._swing_time = torch.zeros_like(self.step_lengths)
        self._lift_position = torch.zeros((*legs, 2), device=self.device)
        self._swing_target = torch.zeros_like(self.step_lengths)
        self._cycle_phase = self._distance_cycle_phase()
        self._cycle_started = torch.zeros_like(self._in_contact)
        self._cycle_time = torch.zeros_like(self.step_lengths)
        self._cycle_landings = torch.zeros_like(self.step_lengths)
        self._cycle_score = torch.zeros_like(self.step_lengths)
        self._step_length_reward = torch.zeros(self.num_envs, device=self.device)

    def _distance_cycle_phase(self):
        # Close the reward window at mid-swing, away from the expected landing.
        return (self._leg_phases() + torch.pi / 2).remainder(2 * torch.pi)

    def set_state(self, name, value):
        if name == "cadence_action":
            self.cadence_action.copy_(value)
        else:
            super().set_state(name, value)

    def _reset_system(self, reset_mask):
        super()._reset_system(reset_mask)
        low, high = self.cfg.control.gait_freq
        self.phase_frequency.masked_fill_(reset_mask[:, None], (low + high) / 2)
        self.cadence_action.masked_fill_(reset_mask[:, None], 0)

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        rows = reset_mask[:, None]
        self._in_contact.masked_fill_(rows, False)
        self._swing_active.masked_fill_(rows, False)
        self._swing_time.masked_fill_(rows, 0)
        self._cycle_started.masked_fill_(rows, False)
        self._cycle_time.masked_fill_(rows, 0)
        self._cycle_landings.masked_fill_(rows, 0)
        self._cycle_score.masked_fill_(rows, 0)
        self._step_length_reward.masked_fill_(reset_mask, 0)
        masked_update(self._cycle_phase, self._distance_cycle_phase(), reset_mask)

    def _resample_commands(self, command_mask):
        if self.playback_commands:
            return
        super()._resample_commands(command_mask)
        # Sample feasible combinations by estimating the commanded planar
        # speed at each hip, including its motion during a turn.
        x, y = self._nominal_foot_xy.unbind(dim=1)
        vx, vy, yaw = self.commands.split(1, dim=1)
        speed = torch.sqrt((vx - yaw * y).square() + (vy + yaw * x).square())
        low, high = self.cfg.control.gait_freq
        rate = torch_rand_float(low, high, (self.num_envs, 1), self.device)
        # Prior rollouts covered roughly two-thirds of a stride during swing.
        variation = torch_rand_float(0.6, 0.8, speed.shape, self.device)
        lengths = (variation * speed / rate).clamp(
            max=self.cfg.commands.max_step_length
        )
        masked_update(self.step_lengths, lengths, command_mask)

    def set_playback_commands(self, velocity, step_lengths):
        self.playback_commands = True
        self.commands[:] = self.commands.new_tensor(velocity)
        self.step_lengths[:] = self.step_lengths.new_tensor(step_lengths)

    def _pre_decimation_step(self):
        super()._pre_decimation_step()
        low, high = self.cfg.control.gait_freq
        target = low + (self.cadence_action.clamp(-1, 1) + 1) * (high - low) / 2
        blend = -math.expm1(-self.dt / self.cfg.control.cadence_time_constant)
        self.phase_frequency.lerp_(target, blend)

    def _post_decimation_step(self):
        self._measure_step_length()
        super()._post_decimation_step()

    def _measure_step_length(self):
        feet = self._rigid_body_pos[:, self.feet_indices, :2]
        load = self.contact_forces[:, self.feet_indices, 2]
        contact = torch.where(self._in_contact, load > 2.0, load > 5.0)
        liftoff = self._in_contact & ~contact
        touchdown = contact & self._swing_active

        self._lift_position.copy_(
            torch.where(liftoff[..., None], feet, self._lift_position)
        )
        self._swing_target.copy_(
            torch.where(liftoff, self.step_lengths, self._swing_target)
        )
        self._swing_active |= liftoff
        self._swing_time.add_(self.dt * (self._swing_active & ~contact))
        landing = touchdown & (
            self._swing_time >= self.cfg.reward_settings.min_swing_time
        )
        distance = (feet - self._lift_position).norm(dim=-1)
        error = (
            distance - self._swing_target
        ) / self.cfg.reward_settings.step_length_tolerance
        self._cycle_score.add_(torch.exp(-error.square()) * landing)
        self._cycle_landings.add_(landing)
        self._swing_active &= ~contact
        self._swing_time.masked_fill_(~self._swing_active, 0)
        self._in_contact.copy_(contact)

        phase = self._distance_cycle_phase()
        wrapped = phase < self._cycle_phase
        self._cycle_phase.copy_(phase)
        self._cycle_time.add_(self.dt)
        # Missing or extra landings score zero. The runner multiplies by dt,
        # so cycle duration keeps faster cadences from earning more per second.
        valid = wrapped & self._cycle_started & (self._cycle_landings == 1)
        self._step_length_reward[:] = (
            self._cycle_score * valid * self._cycle_time / self.dt
        ).mean(dim=1)
        self._cycle_started |= wrapped
        self._cycle_time.masked_fill_(wrapped, 0)
        self._cycle_score.masked_fill_(wrapped, 0)
        self._cycle_landings.masked_fill_(wrapped, 0)

    def _reward_step_length(self):
        return self._step_length_reward
