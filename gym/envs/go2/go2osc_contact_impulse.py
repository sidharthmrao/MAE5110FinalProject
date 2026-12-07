"""Track a separate fore-aft impulse over each foot's scheduled stance."""

import math

import torch
import torch.nn.functional as F

from gym.envs.go2.go2osc import Go2Osc, _heading_horizontal_force


class Go2OscContactImpulse(Go2Osc):
    tracks_forward_force = False
    stance_observer = None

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
        self.measured_impulse.add_(forward_force * physics_dt * was_in_stance)
        self.stance_steps.add_(was_in_stance)

        # A reset can start partway through stance. Only score complete windows.
        scored = stance_ended & self.full_stance
        limit = self.cfg.impulse.limit_bw_s
        error = (self.measured_impulse - self.impulse_command) / limit
        loss = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
        duration_in_control_steps = self.stance_steps / decimation
        # Two feet support the nominal trot. Weight losses by contact duration
        # to keep the scale comparable to the previous dense-equivalent cost.
        self.contact_impulse_reward.sub_(
            0.5 * (loss * duration_in_control_steps * scored).sum(dim=1)
        )
        if self.stance_observer is not None:
            self.stance_observer(was_in_stance, scored)

        self.measured_impulse.masked_fill_(stance_ended, 0)
        self.stance_steps.masked_fill_(stance_ended, 0)
        self.full_stance.masked_fill_(stance_ended, False)

        swing_midpoint = math.pi / 2
        crossed_midpoint = (previous_phase < swing_midpoint) & (phase >= swing_midpoint)
        self._sample_impulse(crossed_midpoint)

    def _post_decimation_step(self):
        super()._post_decimation_step()
        self._update_impulse_observations()

    def _reward_commanded_impulse_tracking(self):
        return self.contact_impulse_reward
