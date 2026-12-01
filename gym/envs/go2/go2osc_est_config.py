"""Go2 phase-force and velocity-tracking task with onboard estimates."""

from gym.envs.go2.go2osc_config import Go2OscCfg, Go2OscRunnerCfg


class Go2OscEstCfg(Go2OscCfg):
    class commands(Go2OscCfg.commands):
        resampling_time = 2.0

        class ranges(Go2OscCfg.commands.ranges):
            lin_vel_x = [0.0, 1.0]
            lin_vel_y = 0.0
            yaw_vel = 0.0

    class osc(Go2OscCfg.osc):
        # Start with a tractable range; expand only after stable evaluation.
        frequency_range = [0.0, 3.0]
        frequency_jitter_hz = 0.25
        phase_jitter_cycles = 0.03
        zero_frequency_fraction = 0.1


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
                tracking_lin_vel = 4.0
                tracking_ang_vel = 1.0
                orientation = 1.0
                ang_vel_xy = 0.01
                torques = 5.0e-6
                action_rate = 0.1
                action_rate2 = 0.01

    class runner(Go2OscRunnerCfg.runner):
        experiment_name = "go2osc_est"
