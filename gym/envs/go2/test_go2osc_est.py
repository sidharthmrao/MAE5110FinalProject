"""Checks for the force/velocity estimator training task; no training run."""

from unittest.mock import patch

import torch

from gym.envs.go2.go2osc_est import Go2OscEst
from gym.envs.go2.go2osc_est_config import Go2OscEstCfg, Go2OscEstRunnerCfg
from gym.utils.task_registry import select_backend, task_registry
from learning.modules import EstimatorActor


def test_estimator_actor_uses_predictions_and_has_supervised_gradient():
    actor = EstimatorActor(
        225, 12, hidden_dims=[32], estimator_obs_start=15, normalize_obs=False
    )
    observations = torch.randn(2, 225)
    labels = torch.zeros(2, 6)

    actions = actor.act_inference(observations)
    assert actions.shape == (2, 12)
    assert actor.estimate(observations).shape == (2, 6)
    assert (actor.estimate(observations)[:, :4] >= 0).all()

    actions.sum().backward()
    assert all(parameter.grad is None for parameter in actor.estimator.parameters())

    actor.zero_grad()
    actor.auxiliary_loss(observations, labels).backward()
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in actor.estimator.parameters()
    )

    restored = EstimatorActor(
        225, 12, hidden_dims=[32], estimator_obs_start=15, normalize_obs=False
    )
    restored.load_state_dict(actor.state_dict())
    assert torch.allclose(restored.act_inference(observations), actions)


def test_go2osc_est_observations_and_targets_are_separate():
    cfg = Go2OscEstCfg()
    train_cfg = Go2OscEstRunnerCfg()
    cfg.env.num_envs = 2
    cfg.seed = 1
    task_registry.convert_frequencies_to_params(cfg, train_cfg)
    backend = select_backend(cfg, "cpu")
    env = Go2OscEst(cfg, "cpu", True, backend)
    try:
        obs = env.get_states(train_cfg.actor.obs)
        labels = env.get_states([train_cfg.actor.auxiliary_target])
        assert "measured_grf" not in train_cfg.actor.obs
        assert "base_lin_vel" not in train_cfg.actor.obs
        assert obs.shape == (2, 225)
        assert torch.allclose(obs[:, 15:], env.estimator_history)
        assert labels.shape == (2, 6)
        assert torch.allclose(env._target_grf().sum(dim=1), torch.ones(2))
        assert torch.isfinite(env._reward_phase_force_tracking()).all()

        with patch.object(cfg.osc, "zero_frequency_fraction", 1.0):
            env._resample_frequency(torch.ones(2, dtype=torch.bool))
        assert (env.phase_frequency == 0).all()
        assert (env.commands[:, 0] == 0).all()
        assert torch.allclose(env._target_grf(), torch.full((2, 4), 0.25))
    finally:
        backend.close()
