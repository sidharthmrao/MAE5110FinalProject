"""Go2 phase-force and velocity-tracking task with onboard estimates."""

from gym.envs.go2.go2osc_config import Go2OscCfg, Go2OscRunnerCfg


class Go2OscEstCfg(Go2OscCfg):
    class env(Go2OscCfg.env):
        termination_height = 0.25

    class init_state(Go2OscCfg.init_state):
        # Start near rest as in playback; do not reward passive initial motion.
        root_vel_range = [
            [-0.1, 0.1],
            [0.0, 0.0],
            [-0.05, 0.05],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]

    class control(Go2OscCfg.control):
        action_limit = 2.0

    class commands(Go2OscCfg.commands):
        resampling_time = 2.0
        resample_on_frequency_change = True

        class ranges(Go2OscCfg.commands.ranges):
            # The exact 0 m/s target is used only for 0 Hz standing.
            lin_vel_x = [0.3, 1.0]
            lin_vel_y = 0.0
            yaw_vel = 0.0

    class osc(Go2OscCfg.osc):
        # Start with a tractable range; expand only after stable evaluation.
        frequency_range = [0.0, 3.0]
        frequency_jitter_hz = 0.25
        phase_jitter_cycles = 0.03
        zero_frequency_fraction = 0.1
        foot_radius_m = 0.022  # URDF sphere radius
        swing_clearance_m = 0.08  # peak sole height above the flat ground


class Go2OscEstRunnerCfg(Go2OscRunnerCfg):
    class actor(Go2OscRunnerCfg.actor):
        class_name = "EstimatorActor"
        # 3 commands + 8 phase values + 4 rates, followed by 5 sensor frames.
        obs = ["commands", "phase_obs", "phase_frequency", "estimator_history"]
        estimator_obs_start = 15
        estimator_hidden_dims = [128, 128]
        estimator_loss_weight = 0.5
        auxiliary_target = "estimator_targets"

        class noise(Go2OscRunnerCfg.actor.noise):
            estimator_history = 0.01

    class critic(Go2OscRunnerCfg.critic):
        class reward(Go2OscRunnerCfg.critic.reward):
            class weights(Go2OscRunnerCfg.critic.reward.weights):
                gait_contact = 0.0
                phase_force_tracking = 2.0
                foot_clearance_tracking = 3.0
                tracking_lin_vel = 6.0
                tracking_ang_vel = 1.0
                orientation = 3.0
                min_base_height = 3.0
                ang_vel_xy = 0.2
                collision = 1.0
                torques = 5.0e-6
                action_rate = 0.1
                action_rate2 = 0.01
                dof_pos_target_limits = 1.0
                excess_joint_action = 0.2

            class termination_weight(Go2OscRunnerCfg.critic.reward.termination_weight):
                # Runner multiplies by 0.02 s, yielding about -4 per fall.
                termination = 200.0

    class runner(Go2OscRunnerCfg.runner):
        experiment_name = "go2osc_est"
