import torch


# Cycle offsets in Go2 leg order: front-left, front-right, rear-left, rear-right.
TROT_PHASE_OFFSETS = {
    "FL_foot": 0.0,
    "FR_foot": 0.5,
    "RL_foot": 0.5,
    "RR_foot": 0.0,
}


def encode_leg_phases(phases):
    """Encode four phases as four sines followed by four cosines."""
    return torch.cat((phases.sin(), phases.cos()), dim=-1)
