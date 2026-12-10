import torch
import math

from gym.envs.go2.go2 import Go2
from gym.envs.go2.go2_oscillators import phase_rate, step, desired_force
from gym.utils.sampling import masked_update
from gym.envs.go2.gait_phase_controller import sample_supported_offsets


class Go2Osc(Go2):
    proprio_history_steps = 8

    def _resample_commands(self, command_mask):
        # Velocity goals are supplied to MPC only; the force policy has none.
        self.commands[command_mask] = 0.0

    def _init_buffers(self):
        super()._init_buffers()

        foot_names = self.robot_layout.body_groups["feet"]
        self._rear_phase_indices = torch.tensor(
            [foot_names.index(name) for name in ("RL_foot", "RR_foot")],
            dtype=torch.long,
            device=self.device,
        )
        self._rear_foot_indices = self.feet_indices[self._rear_phase_indices]

        self.phase = torch.zeros(self.num_envs, 4, device=self.device)
        self.phase_obs = torch.zeros(self.num_envs, 8, device=self.device)

        self.phase_frequency = torch.zeros_like(self.phase)
        self.measured_grf = torch.zeros_like(self.phase)
        self.target_grf = torch.zeros_like(self.phase)
        self.force_vector_ratios = torch.zeros(self.num_envs, 4, 3, device=self.device)
        self.force_vector_ratios[:, :, 2] = 1.0
        self.target_force_vector = torch.zeros(self.num_envs, 12, device=self.device)
        self.next_force_resample_step = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.estimated_grf = torch.zeros_like(self.phase)
        self.proprio_frame_size = 42
        self.proprio_history = torch.zeros(
            self.num_envs,
            self.proprio_frame_size * self.proprio_history_steps,
            device=self.device,
        )
        if getattr(getattr(self.cfg, "gait_training", None), "enabled", False):
            from gym.envs.go2.gait_phase_controller import RandomizedGaitPhaseController

            self.gait_phase_controller = RandomizedGaitPhaseController(self)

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

    def _vertical_grndforce(self):

        weight = 9.81 * self._backend.link_mass.sum(dim=1, keepdim=True)

        forces = self.contact_forces[:, self.feet_indices, 2]

        # Rare contact impulses should not dominate the force reward, critic,
        # or supervised force-estimator target with an unbounded square.
        return (forces / weight).clamp(0.0, 3.0)

    def _update_oscillator_observations(self):

        self.measured_grf = self._vertical_grndforce()

        nominal_force = desired_force(self.phase, self.cfg.osc.amplitude)
        self.target_force_vector = (
            nominal_force[:, :, None] * self.force_vector_ratios
        ).reshape(self.num_envs, 12)
        self.target_grf = self.target_force_vector.reshape(self.num_envs, 4, 3)[:, :, 2]

        self.phase_obs = torch.cat(
            (torch.sin(self.phase), torch.cos(self.phase)), dim=1
        )

        feedback = self._oscillator_feedback()
        natural_rate = phase_rate(
            self.phase,
            feedback,
            self.cfg.osc.omega,
            self.cfg.osc.sigma,
            self.cfg.osc.xi,
        ) / (2 * math.pi)
        controller = getattr(self, "gait_phase_controller", None)
        self.phase_frequency = (
            natural_rate
            if controller is None
            else controller.rate(self.phase, natural_rate)
        )

    def _oscillator_feedback(self):
        # Runs saved before the estimator was introduced used measured force
        # both as an observation and as oscillator feedback.
        source = getattr(
            getattr(self.cfg, "estimator_sensors", None),
            "force_feedback_source",
            "measured",
        )
        if source == "estimated":
            return self.estimated_grf.clamp(0.0, 1.0)
        if source == "measured":
            return self._vertical_grndforce().clamp(0.0, 1.0)
        raise ValueError(f"Invalid force feedback source: {source}")

    def _post_physics_step(self):
        super()._post_physics_step()

        grf = self._oscillator_feedback()

        dt = self.dt / self.cfg.control.decimation

        controller = getattr(self, "gait_phase_controller", None)
        if controller is None:
            self.phase = step(
                self.phase,
                grf,
                self.cfg.osc.omega,
                self.cfg.osc.sigma,
                self.cfg.osc.xi,
                dt,
            )
        else:
            natural_rate = phase_rate(
                self.phase, grf, self.cfg.osc.omega, self.cfg.osc.sigma, self.cfg.osc.xi
            ) / (2 * math.pi)
            rate = controller.rate(self.phase, natural_rate)
            self.phase = (self.phase + 2 * math.pi * rate * dt).remainder(2 * math.pi)
            controller.advance(dt)

        self._update_oscillator_observations()

    def _post_decimation_step(self):
        super()._post_decimation_step()
        if not hasattr(self.cfg, "estimator_sensors"):
            return
        frame = self._proprio_frame()
        if self.cfg.estimator_sensors.add_noise:
            stale = (
                torch.rand(self.num_envs, device=self.device)
                < self.cfg.estimator_sensors.stale_frame_probability
            )
            frame = torch.where(
                stale[:, None],
                self.proprio_history[:, : self.proprio_frame_size],
                frame,
            )
        self.proprio_history = self.proprio_history.roll(
            self.proprio_frame_size, dims=1
        )
        self.proprio_history[:, : self.proprio_frame_size] = frame
        self._resample_force_vectors(
            self.episode_length_buf >= self.next_force_resample_step
        )
        controller = getattr(self, "gait_phase_controller", None)
        if hasattr(controller, "after_control_step"):
            controller.after_control_step()
        self._update_oscillator_observations()

    def _resample_force_vectors(self, mask):
        if getattr(self, "force_vector_override", False):
            return
        count = int(mask.sum())
        if count == 0:
            return
        cfg = self.cfg.force_vector_training
        common = cfg.horizontal_common_limit * (
            2.0 * torch.rand(count, 1, 2, device=self.device) - 1.0
        )
        per_leg = cfg.horizontal_leg_offset_limit * (
            2.0 * torch.rand(count, 4, 2, device=self.device) - 1.0
        )
        horizontal = common + per_leg
        norm = horizontal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        horizontal *= (cfg.horizontal_ratio_limit / norm).clamp(max=1.0)
        low, high = cfg.vertical_scale_range
        vertical = low + (high - low) * torch.rand(count, 4, 1, device=self.device)
        self.force_vector_ratios[mask] = torch.cat((horizontal, vertical), dim=-1)
        low_s, high_s = cfg.resample_interval_s
        low_steps = max(1, round(low_s / self.dt))
        high_steps = max(low_steps, round(high_s / self.dt))
        interval = torch.randint(
            low_steps, high_steps + 1, (count,), device=self.device
        )
        self.next_force_resample_step[mask] = self.episode_length_buf[mask] + interval

    def _check_terminations_and_timeouts(self):
        super()._check_terminations_and_timeouts()
        if not hasattr(self.cfg.env, "max_tilt_deg"):
            return
        self.terminated |= self.projected_gravity[:, 2] > -math.cos(
            math.radians(self.cfg.env.max_tilt_deg)
        )

    def _reward_orientation(self):
        error = self.projected_gravity.clone()
        error[:, 2] += 1.0

        error = 0.5 * torch.sum(error**2, dim=1)

        return 2.0 * torch.exp(-error / self.cfg.reward_settings.tracking_sigma)

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)

        random_phases = 2 * math.pi * torch.rand_like(self.phase)
        if getattr(getattr(self.cfg, "gait_training", None), "enabled", False):
            count = int(reset_mask.sum())
            if count:
                reference = 2 * math.pi * torch.rand(count, 1, device=self.device)
                random_phases[reset_mask] = (
                    reference + sample_supported_offsets(count, self.device)
                ).remainder(2 * math.pi)

        masked_update(self.phase, random_phases, reset_mask)
        controller = getattr(self, "gait_phase_controller", None)
        if controller is not None:
            controller.reset(reset_mask)

        self._resample_force_vectors(reset_mask)

        self.estimated_grf.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        self.dof_pos_target.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        self.dof_pos_history.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        if hasattr(self.cfg, "estimator_sensors"):
            frame = self._proprio_frame().repeat(1, self.proprio_history_steps)
            masked_update(self.proprio_history, frame, reset_mask)

        self._update_oscillator_observations()

    def _reward_rear_swing_clearance(self):
        mid_swing = self.phase[:, self._rear_phase_indices].sin() > 0.5
        height = self._rigid_body_pos[:, self._rear_foot_indices, 2]
        clearance = height - 0.022  # Approximate foot-sphere radius in m.
        shortfall = ((0.020 - clearance) / 0.020).clamp(0.0, 1.0)
        return -(shortfall.square() * mid_swing).mean(dim=1)

    def _reward_force_tracking(self):
        error = self.measured_grf - self.target_grf
        return -torch.mean(error**2, dim=1)

    def _reward_force_vector_tracking(self):
        """Track randomized, phase-dependent per-foot 3D force targets."""
        weight = 9.81 * self._backend.link_mass.sum(dim=1, keepdim=True)
        world_force = (
            self.contact_forces[:, self.feet_indices, :] / weight[:, None, :]
        ).clamp(-3.0, 3.0)
        # Express measured world horizontal force in the same heading frame as
        # the target; world vertical force remains the third component.
        x, y, z, w = self.base_quat.unbind(dim=-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
        cos_yaw, sin_yaw = yaw.cos()[:, None], yaw.sin()[:, None]
        world_x, world_y = world_force[:, :, 0], world_force[:, :, 1]
        measured_heading = torch.stack(
            (
                cos_yaw * world_x + sin_yaw * world_y,
                -sin_yaw * world_x + cos_yaw * world_y,
                world_force[:, :, 2],
            ),
            dim=-1,
        )
        target = self.target_force_vector.reshape(self.num_envs, 4, 3)
        return -(measured_heading - target).square().mean(dim=(1, 2))
