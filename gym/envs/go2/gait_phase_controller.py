"""Phase-rate controllers for gait-conditioned training and playback."""

import math

import torch


# FL, FR, RL, RR. Offsets are relative to the front-left leg.
GAIT_OFFSETS = {
    "trot": (0.0, math.pi, math.pi, 0.0),
    "walk": (0.0, math.pi, 1.5 * math.pi, 0.5 * math.pi),
    "pace": (0.0, math.pi, 0.0, math.pi),
    "bound": (0.0, 0.0, math.pi, math.pi),
    "pronk": (0.0, 0.0, 0.0, 0.0),
}


def has_continuous_stance(offsets, samples=64):
    """Whether at least one leg is in stance throughout a nominal cycle."""
    clock = 2 * math.pi * torch.arange(samples, device=offsets.device) / samples
    return (
        (torch.sin(clock[None, :, None] + offsets[:, None, :]) <= 0)
        .any(dim=2)
        .all(dim=1)
    )


def sample_supported_offsets(count, device):
    """Draw independent phase offsets, rejecting all-swing schedules."""
    offsets = 2 * math.pi * torch.rand(count, 4, device=device)
    offsets[:, 0] = 0
    valid = has_continuous_stance(offsets)
    for _ in range(32):
        if bool(valid.all()):
            break
        candidate = 2 * math.pi * torch.rand(count, 4, device=device)
        candidate[:, 0] = 0
        offsets[~valid] = candidate[~valid]
        valid = has_continuous_stance(offsets)
    if not bool(valid.all()):
        offsets[~valid] = offsets.new_tensor(GAIT_OFFSETS["trot"])
    return offsets


class GaitPhaseController:
    """Regulate phase rates; leave the RL actor and its joint actions intact."""

    def __init__(self, env, gait="trot", frequency_hz=2.0, gain_hz_per_rad=0.5):
        if gait not in GAIT_OFFSETS:
            raise ValueError(f"Unknown gait {gait!r}")
        if not math.isfinite(frequency_hz) or not 1.5 <= frequency_hz <= 2.5:
            raise ValueError("Gait frequency must be between 1.5 and 2.5 Hz")
        if not math.isfinite(gain_hz_per_rad) or gain_hz_per_rad <= 0:
            raise ValueError("Phase correction gain must be positive and finite")
        self.env = env
        self.gait = gait
        self.frequency_hz = frequency_hz
        self.gain_hz_per_rad = gain_hz_per_rad
        self.reference_phase = torch.zeros(env.num_envs, device=env.device)
        self.reset(torch.ones(env.num_envs, dtype=torch.bool, device=env.device))

    def reset(self, mask):
        self.reference_phase[mask] = self.env.phase[mask, 0]

    def set_gait(self, gait):
        if gait not in GAIT_OFFSETS:
            raise ValueError(f"Unknown gait {gait!r}")
        self.gait = gait

    def set_frequency(self, frequency_hz):
        if not math.isfinite(frequency_hz) or not 1.5 <= frequency_hz <= 2.5:
            raise ValueError("Gait frequency must be between 1.5 and 2.5 Hz")
        self.frequency_hz = frequency_hz

    def advance(self, dt):
        self.reference_phase = (
            self.reference_phase + 2 * math.pi * self.frequency_hz * dt
        ).remainder(2 * math.pi)

    def rate(self, phase, natural_rate_hz):
        offsets = phase.new_tensor(GAIT_OFFSETS[self.gait])
        desired = self.reference_phase[:, None] + offsets
        error = torch.atan2(torch.sin(desired - phase), torch.cos(desired - phase))
        correction = (self.gain_hz_per_rad * error).clamp(-0.5, 0.5)
        # 2 Hz is the training oscillator's nominal frequency. Keep the
        # policy-visible rate in its original 1–3 Hz range.
        return (natural_rate_hz + self.frequency_hz - 2.0 + correction).clamp(1.0, 3.0)


class RandomizedGaitPhaseController:
    """Sample independent leg phase targets and rates without phase jumps."""

    def __init__(self, env):
        self.env = env
        cfg = env.cfg.gait_training
        self.cfg = cfg
        n = env.num_envs
        self.offsets = torch.zeros(n, 4, device=env.device)
        self.reference_phase = torch.zeros(n, device=env.device)
        self.frequency_hz = torch.full((n,), 2.0, device=env.device)
        self.rate_bias = torch.zeros(n, 4, device=env.device)
        self.mpc_rate_delta = torch.zeros(n, 4, device=env.device)
        self.elapsed_steps = torch.zeros(n, dtype=torch.long, device=env.device)
        self.next_gait_step = torch.zeros_like(self.elapsed_steps)
        self.next_rate_step = torch.zeros_like(self.elapsed_steps)
        self.next_mpc_step = torch.zeros_like(self.elapsed_steps)

    def _interval_steps(self, seconds, count):
        low, high = (max(1, round(value / self.env.dt)) for value in seconds)
        return torch.randint(low, high + 1, (count,), device=self.env.device)

    def _resample_gait(self, mask, initialize=False):
        count = int(mask.sum())
        if count == 0:
            return
        if initialize:
            phase = self.env.phase[mask]
            self.offsets[mask] = (phase - phase[:, :1]).remainder(2 * math.pi)
        else:
            offsets = sample_supported_offsets(count, self.env.device)
            self.offsets[mask] = offsets
        self.reference_phase[mask] = self.env.phase[mask, 0]
        self.next_gait_step[mask] = self.elapsed_steps[mask] + self._interval_steps(
            self.cfg.gait_change_interval_s, count
        )

    def _resample_rate(self, mask):
        count = int(mask.sum())
        if count == 0:
            return
        low, high = self.cfg.frequency_range_hz
        self.frequency_hz[mask] = low + (high - low) * torch.rand(
            count, device=self.env.device
        )
        span = self.cfg.leg_rate_bias_hz
        self.rate_bias[mask] = (
            2 * torch.rand(count, 4, device=self.env.device) - 1
        ) * span
        self.next_rate_step[mask] = self.elapsed_steps[mask] + self._interval_steps(
            self.cfg.rate_change_interval_s, count
        )

    def reset(self, mask):
        self.elapsed_steps[mask] = 0
        self.mpc_rate_delta[mask] = 0
        self.next_mpc_step[mask] = max(
            1, round(self.cfg.mpc_rate_interval_s / self.env.dt)
        )
        self._resample_gait(mask, initialize=True)
        self._resample_rate(mask)

    def _change_mpc_rate(self, mask):
        count = int(mask.sum())
        if count == 0:
            return
        step = self.cfg.mpc_rate_step_hz
        choice = torch.randint(-1, 2, (count, 4), device=self.env.device)
        self.mpc_rate_delta[mask] = (self.mpc_rate_delta[mask] + choice * step).clamp(
            -self.cfg.mpc_rate_max_offset_hz, self.cfg.mpc_rate_max_offset_hz
        )
        self.next_mpc_step[mask] = self.elapsed_steps[mask] + max(
            1, round(self.cfg.mpc_rate_interval_s / self.env.dt)
        )

    def after_control_step(self):
        self.elapsed_steps += 1
        self._resample_gait(self.elapsed_steps >= self.next_gait_step)
        self._resample_rate(self.elapsed_steps >= self.next_rate_step)
        self._change_mpc_rate(self.elapsed_steps >= self.next_mpc_step)

    def advance(self, dt):
        self.reference_phase = (
            self.reference_phase + 2 * math.pi * self.frequency_hz * dt
        ).remainder(2 * math.pi)

    def rate(self, phase, natural_rate_hz):
        desired = self.reference_phase[:, None] + self.offsets
        error = torch.atan2(torch.sin(desired - phase), torch.cos(desired - phase))
        correction = (self.cfg.phase_gain_hz_per_rad * error).clamp(
            -self.cfg.max_phase_correction_hz, self.cfg.max_phase_correction_hz
        )
        return (
            natural_rate_hz
            + self.frequency_hz[:, None]
            - 2.0
            + self.rate_bias
            + self.mpc_rate_delta
            + correction
        ).clamp(1.0, 3.0)
