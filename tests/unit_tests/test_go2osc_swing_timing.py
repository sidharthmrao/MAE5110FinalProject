"""A missed contact must cost reward even without a touchdown event."""

import math
from types import SimpleNamespace

import torch

from gym.envs.go2.go2osc_swing import Go2OscSwing


def test_contact_timing_checks_liftoff_touchdown_and_missing_events():
    # Each row is an environment with one foot. Compare aligned, late, and
    # missing transitions over the same complete pair of phase windows.
    clock = SimpleNamespace(
        timing_centers=torch.tensor([math.pi, 0.0], dtype=torch.float64),
        timing_half_window=math.radians(30),
        timing_quality=torch.zeros(3, 1, 2, dtype=torch.float64),
        timing_active=torch.zeros(3, 1, 2, dtype=torch.bool),
        phase_frequency=torch.ones(3, 1, dtype=torch.float64),
        timing_cost=torch.zeros(3, dtype=torch.float64),
        dt=1.0,
    )
    for degree in range(125, 400, 5):
        previous = torch.full(
            (3, 1), math.radians(degree - 5) % math.tau, dtype=torch.float64
        )
        clock.phase = torch.full_like(previous, math.radians(degree) % math.tau)
        liftoff = torch.tensor([[degree == 180], [degree == 195], [False]])
        touchdown = torch.tensor([[degree == 360], [degree == 375], [False]])
        Go2OscSwing._score_contact_timing(clock, previous, liftoff, touchdown)

    torch.testing.assert_close(
        clock.timing_cost, torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    )
