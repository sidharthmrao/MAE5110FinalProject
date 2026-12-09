"""Task and runner settings for the distance-commanded trot policy."""

from gym.envs.go2.go2_config import Go2Cfg, Go2RunnerCfg
from gym.envs.go2.go2osc_config import Go2OscCfg


class Go2OscSwingCfg(Go2OscCfg):
    class env(Go2OscCfg.env):
        episode_length_s = 16
        max_tilt_deg = 60.0

    class reward_settings(Go2OscCfg.reward_settings):
        base_height_target = 0.35
        yaw_rate_sigma_rad_s = 0.40

    class estimator_sensors:
        # Physical units before scaling; used in training and estimator evaluation.
        add_noise = True
        gyro_noise_std = 0.02  # rad/s
        gravity_noise_std = 0.01
        joint_pos_noise_std = 0.005  # rad
        joint_vel_noise_std = 0.05  # rad/s
        stale_frame_probability = 0.03

    class push_robots(Go2Cfg.push_robots):
        toggle = True
        interval_s = 3.0
        max_push_vel_xy = 0.15

    class domain_randomization(Go2Cfg.domain_randomization):
        class startup(Go2Cfg.domain_randomization.startup):
            contact_friction_range = [0.4, 1.2]
            link_mass_scale_range = [0.85, 1.15]

    class swing:
        length_range_m = (0.16, 0.26)
        forward_speed_mps = 0.4
        length_tolerance_m = 0.10
        length_huber_delta_m = 0.10
        tracking_loss_scale = 1.5
        # Bottom of the collision sphere in the flat-ground contact direction.
        foot_center_offset_m = (-0.002, 0.0, 0.0)
        foot_radius_m = 0.022
        contact_threshold_bw = 0.05
        contact_release_bw = 0.025
        min_air_time_s = 0.04
        timing_window_deg = 30.0
        slip_speed_m_s = 0.25

    class scaling(Go2OscCfg.scaling):
        swing_length_command = 0.20


class Go2OscSwingRunnerCfg(Go2RunnerCfg):
    class actor(Go2RunnerCfg.actor):
        estimate_state = True
        estimator_hidden_dims = [128, 64]
        obs = [name for name in Go2RunnerCfg.actor.obs if name != "commands"] + [
            "phase_obs",
            "phase_frequency",
            "proprio_history",
            "swing_length_command",
        ]

    class critic(Go2RunnerCfg.critic):
        obs = [name for name in Go2RunnerCfg.critic.obs if name != "commands"] + [
            "phase_obs",
            "phase_frequency",
            "measured_grf",
            "swing_length_command",
        ]

        class reward(Go2RunnerCfg.critic.reward):
            class weights(Go2RunnerCfg.critic.reward.weights):
                lateral_drift = 6.0
                yaw_drift = 4.0
                collision = 2.0
                min_base_height = 1.0
                tracking_lin_vel = 0.0
                tracking_ang_vel = 0.0
                ang_vel_xy = 0.0
                orientation = 0.75
                alive = 3.0
                swing_length = 2.0
                swing_timing = 2.0
                foot_slip = 1.5
                gait_contact = 1.0
                all_feet_unloaded = 2.0

            class termination_weight(Go2RunnerCfg.critic.reward.termination_weight):
                termination = 10.0

    class algorithm(Go2RunnerCfg.algorithm):
        rollout_size = 16384
        batch_size = 2048
        max_gradient_steps = 8
        velocity_loss_coef = 1.0
        grf_loss_coef = 4.0

    class runner(Go2RunnerCfg.runner):
        experiment_name = "go2osc_swing"
        max_iterations = 2000
