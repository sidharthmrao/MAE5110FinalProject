"""Train the signed-impulse Go2 policy on a straight, three-tread staircase."""

import torch

from gym.envs.go2.go2osc_impulse import Go2OscImpulse


class Go2OscStairs(Go2OscImpulse):
    def _init_buffers(self):
        super()._init_buffers()
        self.ascent_episode = torch.zeros_like(self.impulse_complete)
        self.cruise_speed = torch.zeros_like(self.impulse_command)

    def _reset_idx(self, reset_mask):
        cfg = self.cfg.stair_training
        low, high = cfg.cruise_range_m_s
        ascent = torch.rand_like(self.cruise_speed[:, 0]) < cfg.ascent_probability
        cruise = low + (high - low) * torch.rand_like(self.cruise_speed)
        self.ascent_episode.copy_(torch.where(reset_mask, ascent, self.ascent_episode))
        self.cruise_speed.copy_(
            torch.where(reset_mask[:, None], cruise, self.cruise_speed)
        )
        super()._reset_idx(reset_mask)

    def _sample_impulse(self, mask):
        super()._sample_impulse(mask)
        start, tread, _, count = self.cfg.terrain.playback_staircase
        goal = start + (count + 0.5) * tread
        remaining = goal - (self.root_states[:, :1] - self.env_origins[:, :1])
        speed = torch.minimum(self.cruise_speed, (1.2 * remaining).clamp_min(-0.15))
        limit = self.cfg.impulse.limit_bw_s
        command = (
            self.cfg.impulse.velocity_error_gain
            * (speed - self.base_lin_vel[:, :1])
            / 9.81
        )
        ascent = (mask & self.ascent_episode)[:, None]
        self.impulse_command.copy_(
            torch.where(ascent, command.clamp(-limit, limit), self.impulse_command)
        )

    def _reward_stair_swing_clearance(self):
        start, tread, rise, count = self.cfg.terrain.playback_staircase
        cfg = self.cfg.stair_training
        feet = self._rigid_body_pos[:, self.feet_indices] - self.env_origins[:, None]
        x, y, z = feet.unbind(dim=-1)
        # Anticipate the next riser during uphill swing. The actor never
        # receives foot height, stair geometry, or the ascent episode label.
        lookahead = cfg.riser_lookahead_m * self.ascent_episode[:, None]
        landing_x = x + lookahead
        tread_index = ((landing_x - start) / tread).floor().add(1).clamp(0, count)
        on_course = (y.abs() <= 0.5) & (landing_x < start + (count + 2) * tread)
        ground = rise * tread_index * on_course
        height = z - 0.022 - ground
        swing = self.phase.sin() > 0.5
        shortfall = (1 - height / cfg.swing_clearance_m).clamp(0, 1)
        return -(shortfall.square() * swing).mean(dim=1)
