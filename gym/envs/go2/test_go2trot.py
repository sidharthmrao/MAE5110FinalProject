from types import SimpleNamespace

import torch
import pytest

from gym.envs.go2.go2trot import Go2Trot
from gym.envs.go2.go2trot_config import Go2TrotCfg, Go2TrotStrideCfg
from gym.envs.go2.go2trot_stride import Go2TrotStride


def test_contact_strength_uses_each_environments_applied_total_mass():
    task = Go2Trot.__new__(Go2Trot)
    task.feet_indices = torch.arange(4)
    task.contact_forces = torch.zeros(2, 4, 3)
    task.contact_forces[:, :, 2] = 98.1
    task._backend = SimpleNamespace(link_mass=torch.tensor([[5.0, 5.0], [10.0, 10.0]]))

    strength = task._foot_contact_strength()

    torch.testing.assert_close(strength[0], torch.ones(4))
    torch.testing.assert_close(strength[1], torch.full((4,), 0.5))


@pytest.mark.parametrize(
    "targets, expected",
    [
        ([0.2, -0.2, 0.2], -0.16),  # Alternation remains visible.
        ([0.4, 0.2, 0.0], -0.08),  # Equal contributions for a constant rate.
        ([0.2, 0.2, 0.2], 0.0),  # Constant targets have no cost.
    ],
)
def test_action_rate_sums_one_step_and_normalized_two_step_costs(targets, expected):
    task = Go2Trot.__new__(Go2Trot)
    task.num_actuators = 12
    task.dof_pos_history = torch.tensor([[q for q in targets for _ in range(12)]])
    assert task._reward_action_rate().item() == pytest.approx(expected)


def test_yaw_tracking_uses_velocity_error_not_its_square():
    task = Go2Trot.__new__(Go2Trot)
    task.cfg = Go2TrotCfg()
    task.commands = torch.zeros(3, 3)
    task.base_ang_vel = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, -0.5]]
    )
    # Keep the existing 2.5 rad/s error scale; square the error only once.
    torch.testing.assert_close(
        task._reward_tracking_ang_vel(),
        torch.tensor(
            [1.0, torch.exp(torch.tensor(-0.16)), torch.exp(torch.tensor(-0.16))]
        ),
    )


def test_reference_reward_tracks_measured_joints_with_normalized_symmetric_error():
    task = Go2Trot.__new__(Go2Trot)
    task.cfg = Go2TrotCfg()
    # Include a passive joint and permute actuator order.
    task.actuated_dof_indices = torch.tensor([2, 0])
    task.default_dof_pos = torch.tensor([[0.4, 10.0, -0.6]])
    task.gait_reference = torch.tensor([[0.2, -0.1]])
    task.scales = {"dof_pos": torch.tensor([2.0, 1.0, 0.5])}
    task.dof_pos = torch.tensor([[0.3, -99.0, -0.4]])
    assert task._reward_reference_traj().item() == pytest.approx(1.0)
    for sign in [-1, 1]:
        task.dof_pos[0, 0] = 0.3 + sign * 1.0
        task.dof_pos[0, 2] = -0.4 + sign * 0.25
        expected = (
            torch.exp(torch.tensor(-0.25 / task.cfg.reward_settings.tracking_sigma))
            - 0.1
        )
        assert task._reward_reference_traj().item() == pytest.approx(expected.item())


@pytest.mark.parametrize("landing_count, expected", [(0, 0), (1, 1), (2, 0)])
def test_stride_reward_uses_the_command_at_liftoff_and_only_one_landing(
    monkeypatch, landing_count, expected
):
    task = Go2TrotStride.__new__(Go2TrotStride)
    task.cfg = Go2TrotStrideCfg()
    task.dt = 0.02
    task.device = "cpu"
    task.num_envs = 1
    task.feet_indices = torch.arange(4)
    task.phase = torch.zeros(1, 1)
    task.phase_frequency = torch.full((1, 1), 2.0)
    task._gait_phase_offsets = torch.zeros(4)
    task._rigid_body_pos = torch.zeros(1, 4, 3)
    task.contact_forces = torch.zeros_like(task._rigid_body_pos)
    monkeypatch.setattr(Go2Trot, "_init_buffers", lambda self: None)
    task._init_buffers()
    task._cycle_started.fill_(True)
    task.contact_forces[..., 2] = 20
    task._measure_step_length()

    for _ in range(landing_count):
        task.step_lengths.fill_(0.25)
        task.contact_forces.zero_()
        for _ in range(5):
            task._measure_step_length()
        task.step_lengths.fill_(0.60)
        task._rigid_body_pos[..., 1] -= 0.25
        task.contact_forces[..., 2] = 20
        task._measure_step_length()
        assert task._reward_step_length().item() == 0

    task._cycle_phase.fill_(6.0)
    duration = task._cycle_time[0, 0].item() + task.dt
    task._measure_step_length()
    assert task._reward_step_length().item() * task.dt / duration == pytest.approx(
        expected
    )


def test_cadence_action_is_bounded_and_does_not_reset_phase():
    task = Go2TrotStride.__new__(Go2TrotStride)
    task.cfg = Go2TrotStrideCfg()
    task.dt = 0.02
    task.phase = torch.full((2, 1), 0.4)
    task.phase_frequency = torch.full((2, 1), 2.0)
    task.cadence_action = torch.tensor([[-5.0], [5.0]])
    task._pre_decimation_step()
    assert 1.0 < task.phase_frequency[0].item() < 2.0
    assert 2.0 < task.phase_frequency[1].item() < 3.0
    torch.testing.assert_close(task.phase, torch.full((2, 1), 0.4))
