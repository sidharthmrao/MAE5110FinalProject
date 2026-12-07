"""Track a separate fore-aft impulse over each foot's scheduled stance."""

import math

import torch
import torch.nn.functional as F

from gym.envs.go2.go2osc import Go2Osc, _heading_horizontal_force


class Go2OscContactImpulse(Go2Osc):
    tracks_forward_force = False

    def _init_buffers(self):
        super()._init_buffers()
        self.impulse_command = torch.zeros_like(self.phase)
        self.measured_impulse = torch.zeros_like(self.phase)
        self.stance_steps = torch.zeros_like(self.phase)
        self.full_stance = torch.zeros_like(self.phase, dtype=torch.bool)
        self.impulse_obs = self.phase.new_zeros((self.num_envs, 8))
        self.impulse_progress = torch.zeros_like(self.phase)
        self.contact_impulse_reward = torch.zeros(self.num_envs, device=self.device)
        self.manual_leg_impulses = None

    def _sample_impulse(self, mask):
        if self.manual_leg_impulses is None:
            limit = self.cfg.impulse.limit_bw_s
            command = torch.empty_like(self.impulse_command).uniform_(-limit, limit)
            hold = torch.rand_like(command) < self.cfg.impulse.zero_probability
            command.masked_fill_(hold, 0.0)
        else:
            command = self.manual_leg_impulses
        self.impulse_command.copy_(torch.where(mask, command, self.impulse_command))

    def _update_impulse_observations(self):
        limit = self.cfg.impulse.limit_bw_s
        self.impulse_obs[:, :4] = self.impulse_command / limit
        phase = self._force_profile_phase()
        self.impulse_obs[:, 4:] = ((phase - math.pi) / math.pi).clamp_min(0)
        self.impulse_progress.copy_(self.measured_impulse / limit)

    def set_leg_impulses(self, commands):
        """Set playback commands in FL, FR, RL, RR order for the next swing midpoint."""
        commands = torch.as_tensor(
            commands, dtype=self.impulse_command.dtype, device=self.device
        )
        limit = self.cfg.impulse.limit_bw_s
        if commands.shape != (4,) or not (commands.abs() <= limit).all():
            raise ValueError(f"Expected four leg impulses within ±{limit} BW·s")

        self.manual_leg_impulses = commands.clone()

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        self.full_stance[reset_mask] = False
        self.stance_steps[reset_mask] = 0
        self.measured_impulse[reset_mask] = 0
        self.contact_impulse_reward[reset_mask] = 0
        self._sample_impulse(reset_mask[:, None])
        self._update_impulse_observations()

    def _pre_decimation_step(self):
        super()._pre_decimation_step()
        self.contact_impulse_reward.zero_()

    def _post_physics_step(self):
        previous_phase = self._force_profile_phase()
        super()._post_physics_step()
        self._update_stance_impulse(
            previous_phase,
            self._force_profile_phase(),
            _heading_horizontal_force(self)[:, :, 0],
        )

    def _update_stance_impulse(self, previous_phase, phase, forward_force):
        was_in_stance = previous_phase >= math.pi
        in_stance = phase >= math.pi
        stance_ended = was_in_stance & ~in_stance
        self.full_stance |= ~was_in_stance & in_stance

        # Attribute each physics sample to the phase at the start of its step.
        decimation = self.cfg.control.decimation
        physics_dt = self.dt / decimation
        self.stance_steps.add_(was_in_stance)

        # A reset can start partway through stance. Only score complete windows.
        scored = stance_ended & self.full_stance
        duration = self.stance_steps / decimation
        self._record_stance_impulses(
            forward_force, physics_dt, was_in_stance, stance_ended, scored, duration,
        )
        self.stance_steps.masked_fill_(stance_ended, 0)
        self.full_stance.masked_fill_(stance_ended, False)

        swing_midpoint = math.pi / 2
        crossed_midpoint = (previous_phase < swing_midpoint) & (phase >= swing_midpoint)
        self._sample_impulse(crossed_midpoint)

    def _record_stance_impulses(
        self, forward_force, physics_dt, was_in_stance, stance_ended, scored, duration,
    ):
        self.measured_impulse.add_(forward_force * physics_dt * was_in_stance)
        self.contact_impulse_reward.sub_(self._stance_loss(
            self.measured_impulse, self.impulse_command, self.cfg.impulse.limit_bw_s,
            scored, duration,
        ))
        self.measured_impulse.masked_fill_(stance_ended, 0)

    @staticmethod
    def _stance_loss(measured, command, scale, scored, duration):
        error = (measured - command) / scale
        loss = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
        # Two feet support the nominal trot. Weight losses by stance duration
        # to keep the scale comparable to the previous dense-equivalent cost.
        return 0.5 * (loss * duration * scored).sum(dim=1)

    def _post_decimation_step(self):
        super()._post_decimation_step()
        self._update_impulse_observations()

    def _reward_commanded_impulse_tracking(self):
        return self.contact_impulse_reward


class Go2OscVerticalImpulse(Go2OscContactImpulse):
    """Track horizontal and world-up impulses independently on each foot."""

    def _init_buffers(self):
        super()._init_buffers()
        self.vertical_impulse_command = torch.zeros_like(self.phase)
        self.measured_vertical_impulse = torch.zeros_like(self.phase)
        self.vertical_impulse_obs = torch.zeros_like(self.phase)
        self.vertical_impulse_progress = torch.zeros_like(self.phase)
        self.vertical_impulse_reward = torch.zeros_like(self.contact_impulse_reward)
        self.manual_vertical_impulses = None

    def set_leg_vertical_impulses(self, commands):
        """Set positive vertical impulses for subsequent stances, FL/FR/RL/RR."""
        commands = torch.as_tensor(
            commands, dtype=self.vertical_impulse_command.dtype, device=self.device,
        )
        low, high = self.cfg.vertical_impulse.command_range_bw_s
        if commands.shape != (4,) or not ((commands >= low) & (commands <= high)).all():
            raise ValueError(f"Expected four vertical impulses in [{low}, {high}] BW·s")
        self.manual_vertical_impulses = commands.clone()

    def _sample_impulse(self, mask):
        super()._sample_impulse(mask)
        if self.manual_vertical_impulses is None:
            cfg = self.cfg.vertical_impulse
            # In steady trot each foot supplies a quarter of the body-weight
            # impulse over one cycle. Base the command on the current cadence.
            nominal = 0.25 / self.phase_frequency.clamp_min(1.5)
            low, high = cfg.scale_range
            multiplier = torch.empty_like(nominal).uniform_(low, high)
            command = (nominal * multiplier).clamp(*cfg.command_range_bw_s)
        else:
            command = self.manual_vertical_impulses
        self.vertical_impulse_command.copy_(
            torch.where(mask, command, self.vertical_impulse_command)
        )

    def _update_impulse_observations(self):
        super()._update_impulse_observations()
        scale = self.cfg.vertical_impulse.observation_scale_bw_s
        self.vertical_impulse_obs.copy_(self.vertical_impulse_command / scale)
        self.vertical_impulse_progress.copy_(self.measured_vertical_impulse / scale)

    def _reset_idx(self, reset_mask):
        self.measured_vertical_impulse[reset_mask] = 0
        self.vertical_impulse_reward[reset_mask] = 0
        super()._reset_idx(reset_mask)

    def _pre_decimation_step(self):
        super()._pre_decimation_step()
        self.vertical_impulse_reward.zero_()

    def _record_stance_impulses(
        self, forward_force, physics_dt, was_in_stance, stance_ended, scored, duration,
    ):
        super()._record_stance_impulses(
            forward_force, physics_dt, was_in_stance, stance_ended, scored, duration,
        )
        # measured_grf was refreshed by Go2Osc at this physics step.
        self.measured_vertical_impulse.add_(self.measured_grf * physics_dt * was_in_stance)
        self.vertical_impulse_reward.sub_(self._stance_loss(
            self.measured_vertical_impulse, self.vertical_impulse_command,
            self.cfg.vertical_impulse.error_scale_bw_s, scored, duration,
        ))
        self.measured_vertical_impulse.masked_fill_(stance_ended, 0)

    def _reward_commanded_vertical_impulse_tracking(self):
        return self.vertical_impulse_reward
