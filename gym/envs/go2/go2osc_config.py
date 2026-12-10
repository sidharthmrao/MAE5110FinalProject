import math

from gym.envs.go2.go2_config import Go2Cfg, Go2RunnerCfg


class Go2OscCfg(Go2Cfg):
    class env(Go2Cfg.env):
        num_envs = 64
        episode_length_s = 16
        max_tilt_deg = 60.0

    class gait_training:
        enabled = True
        # Each leg starts at an independent phase. Relative phase targets are
        # resampled independently during the episode, with no fixed gait mix.
        frequency_range_hz = [1.5, 2.5]
        leg_rate_bias_hz = 0.15
        gait_change_interval_s = [3.0, 6.0]
        rate_change_interval_s = [1.0, 2.5]
        mpc_rate_interval_s = 0.2
        mpc_rate_step_hz = 0.1
        mpc_rate_max_offset_hz = 0.3
        phase_gain_hz_per_rad = 0.5
        max_phase_correction_hz = 0.5

    class reward_settings(Go2Cfg.reward_settings):
        base_height_target = 0.35

    class force_vector_training:
        # Forces are in fractions of body weight, in a heading-aligned frame.
        # Shared translation and leg-specific offsets cover the MPC's
        # translation and yaw force commands during training.
        horizontal_ratio_limit = 0.25
        horizontal_common_limit = 0.18
        horizontal_leg_offset_limit = 0.10
        vertical_scale_range = [0.9, 1.1]
        resample_interval_s = [0.4, 1.2]

    class estimator_sensors:
        # Physical units before scaling; used in training and estimator evaluation.
        add_noise = True
        gyro_noise_std = 0.02  # rad/s
        gravity_noise_std = 0.01
        joint_pos_noise_std = 0.005  # rad
        joint_vel_noise_std = 0.05  # rad/s
        stale_frame_probability = 0.03
        force_feedback_source = "estimated"  # "measured" is for evaluation only.

    class push_robots(Go2Cfg.push_robots):
        toggle = True
        interval_s = 3.0
        max_push_vel_xy = 0.15

    class domain_randomization(Go2Cfg.domain_randomization):
        class startup(Go2Cfg.domain_randomization.startup):
            contact_friction_range = [0.4, 1.2]
            link_mass_scale_range = [0.85, 1.15]

    class init_state(Go2Cfg.init_state):
        reset_mode = "reset_to_basic"

    class control(Go2Cfg.control):
        ctrl_frequency = 50
        desired_sim_frequency = 200

    class osc:
        omega = 2.0
        sigma = 1.0
        xi = 0.0
        amplitude = math.pi / 4

    class commands(Go2Cfg.commands):
        small_command_threshold = 0.0

        class ranges(Go2Cfg.commands.ranges):
            lin_vel_x = [0.0, 1.0]
            lin_vel_y = 0.3
            yaw_vel = 0.6

    class scaling(Go2Cfg.scaling):
        dof_pos_target = 4 * [0.2, 0.3, 0.3]

    class asset(Go2Cfg.asset):
        penalize_contacts_on = ["thigh", "calf"]


class Go2OscRunnerCfg(Go2RunnerCfg):
    class actor(Go2RunnerCfg.actor):
        estimate_state = True
        estimator_hidden_dims = [128, 64]
        obs = [name for name in Go2RunnerCfg.actor.obs if name != "commands"] + [
            "target_force_vector",
            "phase_obs",
            "phase_frequency",
            "proprio_history",
        ]

        class noise(Go2RunnerCfg.actor.noise):
            base_ang_vel = 0.02
            projected_gravity = 0.01
            dof_pos_obs = 0.005
            dof_vel = 0.05

    class critic(Go2RunnerCfg.critic):
        obs = [name for name in Go2RunnerCfg.critic.obs if name != "commands"] + [
            "target_force_vector",
            "phase_obs",
            "phase_frequency",
            "measured_grf",
            "target_grf",
        ]

        class reward(Go2RunnerCfg.critic.reward):
            class weights(Go2RunnerCfg.critic.reward.weights):
                force_tracking = 12.0
                force_vector_tracking = 12.0
                rear_swing_clearance = 0.5
                collision = 2.0
                min_base_height = 1.5  # Was 3 before
                tracking_lin_vel = 0.0
                tracking_ang_vel = 0.0
                ang_vel_xy = 0.0
                orientation = 3.0

            class termination_weight(Go2RunnerCfg.critic.reward.termination_weight):
                termination = 10.0

    class algorithm(Go2RunnerCfg.algorithm):
        rollout_size = 16384
        batch_size = 2048
        max_gradient_steps = 8
        velocity_loss_coef = 1.0
        grf_loss_coef = 4.0

    class runner(Go2RunnerCfg.runner):
        experiment_name = "go2osc"
        max_iterations = 2000
