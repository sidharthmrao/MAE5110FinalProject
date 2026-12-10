"""Simulation prototype for straight-line Go2 oscillator MPC."""

import math

import torch

from gym.envs.go2.gait_phase_controller import GAIT_OFFSETS


class PhaseRateMPC:
    """Short-horizon frequency MPC; all legs keep their gait phase offsets.

    The nominal 0.48 m/s per Hz response comes from Go2Osc playback sweeps.
    It is only a local model and should be recalibrated for a new policy.
    """

    def __init__(self, env, gait="trot", frequency_hz=2.0):
        if gait is not None and gait not in GAIT_OFFSETS:
            raise ValueError(f"Unknown gait {gait!r}")
        if not math.isfinite(frequency_hz) or not 1.5 <= frequency_hz <= 2.5:
            raise ValueError("frequency_hz must be in [1.5, 2.5]")
        self.env = env
        self.offsets = (
            None
            if gait is None
            else torch.tensor(GAIT_OFFSETS[gait], device=env.device)
        )
        self.frequency_hz = frequency_hz
        self.current_rate = torch.full((1, 4), frequency_hz, device=env.device)
        self.reference_phase = torch.zeros(1, device=env.device)
        self.filtered_speed = None
        self.control_steps = 0
        self.update_interval = max(1, round(0.20 / env.dt))
        self.warmup_steps = max(0, round(1.0 / env.dt))
        self.prediction_times = torch.arange(1, 9, device=env.device) * 0.05

    def reset(self, mask):
        self.current_rate[mask] = self.frequency_hz
        self.reference_phase[mask] = self.env.phase[mask, 0]
        self.filtered_speed = None
        self.control_steps = 0

    def rate(self, phase, natural_rate_hz):
        desired = self.reference_phase[:, None] + self.offsets
        error = desired - phase
        correction = (0.5 * torch.atan2(error.sin(), error.cos())).clamp(-0.5, 0.5)
        return (natural_rate_hz + self.current_rate - 2.0 + correction).clamp(1.0, 3.0)

    def advance(self, dt):
        self.reference_phase = (
            self.reference_phase + 2 * math.pi * self.current_rate[:, 0] * dt
        ).remainder(2 * math.pi)

    def plan(self, estimated_velocity, target_speed):
        """Choose a shared phase-rate command using estimated forward speed."""
        speed = estimated_velocity[0]
        if self.filtered_speed is None:
            self.filtered_speed = speed.clone()
        else:
            alpha = self.env.dt / (0.30 + self.env.dt)
            self.filtered_speed += alpha * (speed - self.filtered_speed)
        self.control_steps += 1
        if (
            self.control_steps <= self.warmup_steps
            or self.control_steps % self.update_interval
        ):
            return self.current_rate[0].clone()

        current = self.current_rate[0, 0]
        candidates = (current + current.new_tensor((-0.10, 0.0, 0.10))).clamp(1.5, 2.5)
        steady_speed = self.filtered_speed + 0.48 * (candidates - current)
        response = 1 - torch.exp(-self.prediction_times / 0.40)
        predicted = (
            self.filtered_speed
            + (steady_speed - self.filtered_speed)[:, None] * response
        )
        cost = (predicted - target_speed).square().mean(dim=1)
        cost += 0.002 * (candidates - current).square()
        chosen = candidates[cost.argmin()]
        return chosen.expand(4).clone()

    def set_rate(self, rate):
        self.current_rate[0] = rate


class FreePhaseRateMPC(PhaseRateMPC):
    """Search leg rates and foot-force targets without prescribed gait offsets.

    Forward response is calibrated locally. Lateral/yaw response uses a
    phase-dependent force proxy and has not been identified for this policy.
    """

    def __init__(self, env, frequency_hz=2.0):
        super().__init__(env, gait=None, frequency_hz=frequency_hz)
        identity = torch.eye(4, device=env.device)
        self.candidate_offsets = torch.cat(
            (
                torch.zeros(1, 4, device=env.device),
                0.10 * torch.ones(1, 4, device=env.device),
                -0.10 * torch.ones(1, 4, device=env.device),
                0.10 * identity,
                -0.10 * identity,
            )
        )
        self.current_force_command = torch.zeros(3, device=env.device)
        force_eye = torch.eye(3, device=env.device)
        self.force_candidate_offsets = torch.cat(
            (torch.zeros(1, 3, device=env.device), 0.05 * force_eye, -0.05 * force_eye)
        )

    def reset(self, mask):
        self.current_rate[mask] = self.frequency_hz
        self.current_force_command.zero_()
        self.filtered_speed = None
        self.control_steps = 0

    @staticmethod
    def _force_ratios(commands):
        side = commands.new_tensor([1.0, -1.0, 1.0, -1.0])
        x = commands[..., 0, None] - commands[..., 2, None] * side
        y = commands[..., 1, None].expand_as(x)
        horizontal = torch.stack((x, y), dim=-1)
        norm = horizontal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        horizontal = horizontal * (0.25 / norm).clamp(max=1.0)
        return torch.cat((horizontal, torch.ones_like(horizontal[..., :1])), dim=-1)

    def force_ratios(self):
        """Per-foot heading-frame force ratios for the policy target."""
        return self._force_ratios(self.current_force_command)

    def rate(self, phase, natural_rate_hz):
        return (natural_rate_hz + self.current_rate - 2.0).clamp(1.0, 3.0)

    def advance(self, dt):
        pass

    def plan(
        self,
        phase,
        feet_relative,
        estimated_velocity,
        measured_yaw_rate,
        targets,
        observed_rate_hz,
    ):
        state = torch.cat((estimated_velocity, measured_yaw_rate.reshape(1)))
        if self.filtered_speed is None:
            self.filtered_speed = state.clone()
        else:
            alpha = self.env.dt / (0.30 + self.env.dt)
            self.filtered_speed += alpha * (state - self.filtered_speed)
        self.control_steps += 1
        if (
            self.control_steps <= self.warmup_steps
            or self.control_steps % self.update_interval
        ):
            return self.current_rate[0].clone()

        current = self.current_rate[0]
        candidates = (current + self.candidate_offsets).clamp(1.5, 2.5)
        force_limits = self.current_force_command.new_tensor((0.18, 0.18, 0.10))
        force_candidates = (
            self.current_force_command + self.force_candidate_offsets
        ).clamp(-force_limits, force_limits)
        force_ratios = self._force_ratios(force_candidates)
        effective_rates = (candidates + observed_rate_hz - current).clamp(1.0, 3.0)
        future_phase = phase[None, None, :] + (
            2
            * math.pi
            * self.prediction_times[None, :, None]
            * effective_rates[:, None, :]
        )
        forces = (math.pi / 4) * (-future_phase.sin()).clamp_min(0.0)
        baseline_phase = phase[None, :] + (
            2 * math.pi * self.prediction_times[:, None] * observed_rate_hz[None, :]
        )
        baseline_forces = (math.pi / 4) * (-baseline_phase.sin()).clamp_min(0.0)
        leg_height = (-feet_relative[:, 2]).clamp_min(0.10)
        horizontal_slope = (-feet_relative[:, :2] / leg_height[:, None]).clamp(
            -0.6, 0.6
        )
        force_delta = forces - baseline_forces[None]
        force_acceleration = 0.25 * 9.81 * (force_delta @ horizontal_slope)
        force_speed_change = (0.05 * force_acceleration).cumsum(dim=1)
        response = 1 - torch.exp(-self.prediction_times / 0.40)
        shared_speed_change = (0.48 * (candidates.mean(dim=1) - current.mean()))[
            :, None
        ] * response
        horizontal_force = (
            forces[:, None, :, :, None] * force_ratios[None, :, None, :, :2]
        )
        force_command_speed_change = (
            9.81 * 0.05 * horizontal_force.sum(dim=3).cumsum(dim=2)
        )
        predicted_xy = (
            self.filtered_speed[:2]
            + force_speed_change[:, None]
            + force_command_speed_change
        )
        predicted_xy[:, :, :, 0] += shared_speed_change[:, None]
        # Vertical support imbalance across the left/right feet is only a
        # rough yaw proxy: actual yaw depends on unmodeled tangential forces.
        yaw_acceleration = 12.0 * (force_delta @ feet_relative[:, 1])
        horizontal_yaw_moment = (
            feet_relative[None, None, None, :, 0] * horizontal_force[..., 1]
            - feet_relative[None, None, None, :, 1] * horizontal_force[..., 0]
        ).sum(dim=3)
        predicted_yaw = (
            self.filtered_speed[2]
            + (0.05 * yaw_acceleration).cumsum(dim=1)[:, None]
            + (12.0 * 0.05 * horizontal_yaw_moment).cumsum(dim=2)
        )
        error = predicted_xy - targets[:2]
        speed_cost = error[:, :, :, 0].square().mean(dim=2)
        speed_cost += 3.0 * error[:, :, :, 1].square().mean(dim=2)
        speed_cost += 0.5 * (predicted_yaw - targets[2]).square().mean(dim=2)
        support_cost = (forces.sum(dim=-1) - 1.0).square().mean(dim=1)
        rate_cost = (candidates - current).square().mean(dim=1)
        force_cost = force_candidates.square().mean(dim=1)
        force_change_cost = (
            (force_candidates - self.current_force_command).square().mean(dim=1)
        )
        cost = (
            speed_cost
            + 0.08 * support_cost[:, None]
            + 0.002 * rate_cost[:, None]
            + 0.01 * force_cost[None]
            + 0.01 * force_change_cost[None]
        )
        best = cost.reshape(-1).argmin()
        rate_index = torch.div(best, force_candidates.shape[0], rounding_mode="floor")
        force_index = best % force_candidates.shape[0]
        self.current_force_command = force_candidates[force_index].clone()
        return candidates[rate_index]


class OscillatorMPC:
    """Select a rate and force profile by short-horizon shooting.

    The Phase 2 model estimates horizontal acceleration from the geometry of
    each support leg and the requested vertical force.
    """

    def __init__(self, dt, lateral_weight=0.0):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("A positive control period is required")
        if not math.isfinite(lateral_weight) or lateral_weight < 0:
            raise ValueError("Lateral tracking weight must be finite and nonnegative")
        self.dt = dt
        self.lateral_weight = lateral_weight
        self.traction = torch.zeros(4)
        zero = torch.zeros(1, 4)
        identity = torch.eye(4)
        self.rate_offsets = torch.cat((zero, 0.1 * identity, -0.1 * identity))
        self.amplitude_offsets = torch.cat((zero, 0.05 * identity, -0.05 * identity))
        self.prediction_times = torch.arange(1, 9) * 0.05

    def plan(self, phase, nominal_rate, foot_forces, body_weight, speed, speed_ref):
        """Return per-foot rate in Hz and phase-dependent peak GRF in body weights."""
        normal_force = foot_forces[:, 2]
        contact = normal_force > 0.05 * body_weight
        traction = (foot_forces[:, 0] / normal_force.clamp_min(1e-6)).clamp(-0.6, 0.6)
        self.traction[contact] = 0.8 * self.traction[contact] + 0.2 * traction[contact]

        return self._select(
            phase, nominal_rate, self.traction[:, None], speed, speed_ref
        )

    def plan_from_geometry(
        self,
        phase,
        omega,
        feet_relative,
        velocity,
        velocity_ref,
        *,
        stair_approach=None,
    ):
        """Estimate axial leg forces in a gravity-aligned heading frame.

        The model holds momentary fore-aft and lateral leg slopes fixed
        over the prediction horizon.
        """
        leg_height = (-feet_relative[:, 2]).clamp_min(0.10)
        force_ratio = (-feet_relative[:, :2] / leg_height[:, None]).clamp(-0.6, 0.6)
        return self._select(
            phase, omega, force_ratio, velocity, velocity_ref, stair_approach
        )

    def _select(
        self,
        phase,
        nominal_rate,
        force_ratio,
        velocity,
        velocity_ref,
        stair_approach=None,
    ):
        rates = nominal_rate + self.rate_offsets
        amplitudes = (math.pi / 4) * (1 + self.amplitude_offsets)
        predicted_phase = (
            phase[None, None, :]
            + 2 * math.pi * self.prediction_times[None, :, None] * rates[:, None, :]
        )
        force = amplitudes[:, None, :] * (-predicted_phase.sin()).clamp_min(0)
        acceleration = 9.81 * (force @ force_ratio)
        predicted_velocity = velocity + (0.05 * acceleration).cumsum(dim=1)

        error = (predicted_velocity - velocity_ref).square().mean(dim=1)
        speed_cost = error[:, 0]
        if error.shape[-1] == 2:
            speed_cost = speed_cost + self.lateral_weight * error[:, 1]
        support_cost = (force.sum(dim=-1) - 1).square().mean(dim=-1)
        change_cost = self.rate_offsets.square().sum(dim=-1)
        change_cost += self.amplitude_offsets.square().sum(dim=-1)
        cost = speed_cost + 0.1 * support_cost + 0.1 * change_cost
        if stair_approach is not None:
            # Bias feet just short of an uphill edge toward swing. The policy
            # still decides joint motion from its existing oscillator inputs.
            early_stance = force[:, :3].mean(dim=1)
            cost = cost + early_stance @ stair_approach
        best = cost.argmin()
        return rates[best], amplitudes[best]

    def advance(self, phase, rate, amplitude):
        phase = (phase + 2 * math.pi * rate * self.dt).remainder(2 * math.pi)
        return phase, amplitude * (-phase.sin()).clamp_min(0)
