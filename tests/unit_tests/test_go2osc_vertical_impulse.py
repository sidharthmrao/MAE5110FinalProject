import math

import pytest
import torch

import gym.envs  # noqa: F401
from gym.utils.task_registry import task_registry
from scripts.play import get_play_args


def test_per_leg_vertical_impulse_scores_complete_stance_only():
    cfg, train = task_registry.get_cfgs("go2osc_vertical_impulse")
    cfg.seed = 7
    cfg.env.num_envs = 1
    task_registry.convert_frequencies_to_params(cfg, train)
    env = task_registry.make_env(
        "go2osc_vertical_impulse", cfg, device="cpu", headless=True, backend="mujoco",
    )
    try:
        env.set_leg_impulses([0, 0, 0, 0])
        env.set_leg_vertical_impulses([0.125, 0.15, 0.125, 0.125])
        env._reset_idx(torch.ones(1, dtype=torch.bool))
        env._pre_decimation_step()
        torch.testing.assert_close(
            env.vertical_impulse_obs, torch.tensor([[1, 1.2, 1, 1]]),
        )
        env.measured_grf.fill_(0.5)
        forward_force = torch.zeros_like(env.phase)
        swing = torch.zeros_like(env.phase)
        stance = torch.full_like(env.phase, 1.5 * math.pi)
        # Finish the partial stance created by reset. It must contribute no reward.
        env._update_stance_impulse(stance, swing, forward_force)
        assert env.vertical_impulse_reward.item() == 0

        env._update_stance_impulse(swing, stance, forward_force)
        for _ in range(49):
            env._update_stance_impulse(stance, stance, forward_force)
        assert env.vertical_impulse_reward.item() == 0
        env._update_stance_impulse(stance, swing, forward_force)
        # All four deliver 0.125 BW·s in 0.25 s. Only FR misses by 0.025.
        # Normalized Huber loss is 0.5 for FR over 12.5 control steps.
        assert env.vertical_impulse_reward.item() == pytest.approx(-3.125, abs=3e-5)
        assert env.contact_impulse_reward.item() == 0
        assert not env.measured_vertical_impulse.any()
    finally:
        env._backend.close()


def test_play_accepts_both_impulse_modes():
    args = get_play_args([
        "--task", "go2osc_vertical_impulse",
        "--leg-impulses", "0.01", "0", "0", "-0.01",
        "--leg-vertical-impulses", "0.11", "0.14", "0.14", "0.11",
    ])
    assert args.leg_impulses == [0.01, 0, 0, -0.01]
    assert args.leg_vertical_impulses == [0.11, 0.14, 0.14, 0.11]
