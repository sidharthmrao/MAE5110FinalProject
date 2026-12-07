import math
from types import SimpleNamespace

import pytest
import torch

from gym.envs.go2.gait_phase_controller import (
    GAIT_OFFSETS,
    GaitPhaseController,
    RandomizedGaitPhaseController,
    has_continuous_stance,
)
from gym.envs.go2.go2osc_config import Go2OscCfg, Go2OscImpulseCfg
from scripts.play import install_gait_keyboard


def test_phase_rate_controller_converges_and_stays_in_policy_range():
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        phase=torch.tensor([[0.0, 2.0, 4.0, 1.0], [1.0, 5.0, 0.0, 3.0]]),
    )
    controller = GaitPhaseController(env, gait="trot", frequency_hz=2.0)
    for _ in range(500):
        rate = controller.rate(env.phase, torch.full_like(env.phase, 2.0))
        assert torch.all((rate >= 1.0) & (rate <= 3.0))
        env.phase = (env.phase + 2 * math.pi * rate * 0.01).remainder(2 * math.pi)
        controller.advance(0.01)
    desired = controller.reference_phase[:, None] + env.phase.new_tensor(GAIT_OFFSETS["trot"])
    error = torch.atan2(torch.sin(desired - env.phase), torch.cos(desired - env.phase))
    assert error.abs().max() < 0.1


def test_gait_change_and_masked_reset():
    env = SimpleNamespace(num_envs=2, device="cpu", phase=torch.zeros(2, 4))
    controller = GaitPhaseController(env)
    controller.advance(0.1)
    previous = controller.reference_phase[1].clone()
    env.phase[0, 0] = 1.3
    controller.reset(torch.tensor([True, False]))
    assert controller.reference_phase[0] == pytest.approx(1.3)
    assert controller.reference_phase[1] == previous
    controller.set_gait("walk")
    controller.set_frequency(2.3)
    assert controller.gait == "walk" and controller.frequency_hz == 2.3
    with pytest.raises(ValueError):
        controller.set_frequency(3.5)


def test_viewer_keys_change_gait_and_frequency_without_swallowing_teleop():
    forwarded = []
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        phase=torch.zeros(1, 4),
        _backend=SimpleNamespace(_viewer_key_callback=forwarded.append),
    )
    env._update_oscillator_observations = lambda: None
    env.gait_phase_controller = GaitPhaseController(env)
    install_gait_keyboard(env)
    env._backend._viewer_key_callback(ord("2"))
    env._backend._viewer_key_callback(ord("]"))
    env._backend._viewer_key_callback(ord("I"))
    assert env.gait_phase_controller.gait == "walk"
    assert env.gait_phase_controller.frequency_hz == pytest.approx(2.1)
    assert forwarded == [ord("I")]


def test_training_controller_samples_gaits_and_changes_rates_without_phase_jumps():
    torch.manual_seed(7)
    count = 64
    env = SimpleNamespace(
        num_envs=count,
        device="cpu",
        dt=0.02,
        cfg=Go2OscCfg(),
        phase=2 * math.pi * torch.rand(count, 4),
    )
    controller = RandomizedGaitPhaseController(env)
    controller.training_iteration = None  # exercise unrestricted diagnostic mode
    controller.reset(torch.ones(count, dtype=torch.bool))
    rate = controller.rate(env.phase, torch.full_like(env.phase, 2.0))
    assert rate.min() >= -2.5 and rate.max() <= 2.5
    assert (rate < 0).any() and (rate > 0).any() and (rate == 0).any()
    initial = rate.clone()
    for _ in range(310):
        previous_phase = env.phase.clone()
        controller.after_control_step()
        assert torch.equal(env.phase, previous_phase)
    assert not torch.equal(controller.current_rate, initial)
    before = controller.current_rate.clone()
    mask = torch.zeros(count, dtype=torch.bool)
    mask[0] = True
    controller.reset(mask)
    assert torch.equal(controller.current_rate[1:], before[1:])


@pytest.mark.parametrize("cfg", [Go2OscCfg, Go2OscImpulseCfg])
def test_curriculum_starts_in_trot_and_only_switches_modes_at_reset(cfg):
    torch.manual_seed(19)
    env = SimpleNamespace(num_envs=512, device="cpu", dt=0.02,
        cfg=cfg(), phase=2 * math.pi * torch.rand(512, 4))
    controller = RandomizedGaitPhaseController(env)
    mask = torch.ones(512, dtype=torch.bool)
    controller.reset(mask)
    assert not controller.free_episode.any()
    relative = (env.phase - env.phase[:, :1]).remainder(2 * math.pi)
    torch.testing.assert_close(relative, env.phase.new_tensor(GAIT_OFFSETS["trot"]).expand(512, -1), atol=1e-6, rtol=0)
    assert has_continuous_stance(relative).all()
    torch.testing.assert_close(controller.current_rate, controller.current_rate[:, :1].expand(-1, 4))
    phase = env.phase.clone()
    controller.training_iteration = 750
    assert controller.free_probability == pytest.approx(0.4)
    controller.after_control_step()
    assert not controller.free_episode.any()
    torch.testing.assert_close(env.phase, phase)
    controller.training_iteration = 1200
    assert controller.free_probability == pytest.approx(0.8)
    controller.reset(mask)
    assert 0.7 < controller.free_episode.float().mean() < 0.9
    assert (controller.current_rate[controller.free_episode] < 0).any()
    rates = controller.current_rate[~controller.free_episode]
    torch.testing.assert_close(rates, rates[:, :1].expand(-1, 4))
