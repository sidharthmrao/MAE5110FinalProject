import math

from gym.envs.go2.go2_config import Go2Cfg, Go2RunnerCfg


class Go2OscCfg(Go2Cfg):
    class env(Go2Cfg.env):
        num_envs = 64
        episode_length_s = 16
        max_tilt_deg = 60.0

    class gait_training:
        enabled = True
        # Mix supported trot and free signed-rate episodes as training progresses.
        curriculum_start_iteration = 300
        curriculum_end_iteration = 1200
        max_free_probability = 0.8
        rate_change_interval_s = [1.0, 2.5]

    class reward_settings(Go2Cfg.reward_settings):
        base_height_target = 0.35
        forward_impulse_window_s = 0.25

    class peak_force_training:
        # Shared peak vertical force, as a fraction of total body weight.
        range = [0.9 * math.pi / 4, 1.1 * math.pi / 4]
        command_step = 0.05 * math.pi / 4
        resample_interval_s = [0.2, 0.2]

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

    class init_state(Go2Cfg.init_state):
        reset_mode = "reset_to_basic"

    class control(Go2Cfg.control):
        ctrl_frequency = 50
        desired_sim_frequency = 200

    class osc:
        omega = 2.0
        amplitude = math.pi / 4

    class commands(Go2Cfg.commands):
        small_command_threshold = 0.0

        class ranges(Go2Cfg.commands.ranges):
            lin_vel_x = [-1.0, 1.0]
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
        obs = [
            name for name in Go2RunnerCfg.actor.obs if name != "commands"
        ] + [
            "peak_force_command",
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
        obs = [
            name for name in Go2RunnerCfg.critic.obs if name != "commands"
        ] + [
            "peak_force_command",
            "phase_obs",
            "phase_frequency",
            "measured_grf",
            "target_grf",
        ]

        class reward(Go2RunnerCfg.critic.reward):
            class weights(Go2RunnerCfg.critic.reward.weights):
                force_vertical_tracking = 12.0
                force_forward_tracking = 2.0
                forward_impulse_tracking = 0.5
                lateral_drift = 3.0
                yaw_drift = 1.0
                rear_swing_clearance = 0.5
                collision = 2.0
                min_base_height = 1.0
                tracking_lin_vel = 0.0
                tracking_ang_vel = 0.0
                ang_vel_xy = 0.0
                orientation = 0.75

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


class Go2OscImpulseCfg(Go2OscCfg):
    class impulse:
        window_s = 0.24
        limit_bw_s = 0.025
        zero_probability = 0.25
        velocity_error_gain = 0.5

    class gait_training(Go2OscCfg.gait_training):
        # Learn signed response with coordinated trot phases.
        max_free_probability = 0.0


class Go2OscImpulseRunnerCfg(Go2OscRunnerCfg):
    class actor(Go2OscRunnerCfg.actor):
        obs = Go2OscRunnerCfg.actor.obs + ["impulse_obs"]

    class critic(Go2OscRunnerCfg.critic):
        obs = Go2OscRunnerCfg.critic.obs + ["impulse_obs", "impulse_progress"]

        class reward(Go2OscRunnerCfg.critic.reward):
            class weights(Go2OscRunnerCfg.critic.reward.weights):
                force_vertical_tracking = 0.0
                force_vertical_support = 12.0
                force_forward_tracking = 0.0
                forward_impulse_tracking = 0.0
                commanded_impulse_tracking = 2.0

    class runner(Go2OscRunnerCfg.runner):
        experiment_name = "go2osc_impulse"


class Go2OscContactImpulseCfg(Go2OscImpulseCfg):
    class impulse:
        # A trot support pair can request at most the original net limit.
        limit_bw_s = 0.0125
        zero_probability = 0.25


class Go2OscContactImpulseRunnerCfg(Go2OscImpulseRunnerCfg):
    class critic(Go2OscImpulseRunnerCfg.critic):
        class reward(Go2OscImpulseRunnerCfg.critic.reward):
            class weights(Go2OscImpulseRunnerCfg.critic.reward.weights):
                lateral_drift = 0.0
                yaw_drift = 0.0

    class runner(Go2OscImpulseRunnerCfg.runner):
        experiment_name = "go2osc_contact_impulse"


class Go2OscVerticalImpulseCfg(Go2OscContactImpulseCfg):
    class vertical_impulse:
        scale_range = [0.8, 1.2]
        command_range_bw_s = [0.08, 0.20]
        observation_scale_bw_s = 0.125
        error_scale_bw_s = 0.025


class Go2OscVerticalImpulseRunnerCfg(Go2OscContactImpulseRunnerCfg):
    class actor(Go2OscContactImpulseRunnerCfg.actor):
        obs = Go2OscContactImpulseRunnerCfg.actor.obs + ["vertical_impulse_obs"]

    class critic(Go2OscContactImpulseRunnerCfg.critic):
        obs = Go2OscContactImpulseRunnerCfg.critic.obs + [
            "vertical_impulse_obs", "vertical_impulse_progress",
        ]

        class reward(Go2OscContactImpulseRunnerCfg.critic.reward):
            class weights(Go2OscContactImpulseRunnerCfg.critic.reward.weights):
                force_vertical_support = 4.0
                commanded_vertical_impulse_tracking = 2.0

    class runner(Go2OscContactImpulseRunnerCfg.runner):
        experiment_name = "go2osc_vertical_impulse"
