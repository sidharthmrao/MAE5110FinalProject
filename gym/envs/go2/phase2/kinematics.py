"""Go2 foot kinematics in canonical FL, FR, RL, RR joint order."""

import torch


def foot_positions(joint_positions):
    """Return foot-link origins relative to the base, in its body frame."""
    hip, thigh, calf = joint_positions.reshape(4, 3).unbind(dim=-1)
    front_sign = joint_positions.new_tensor([1, 1, -1, -1])
    side_sign = joint_positions.new_tensor([1, -1, 1, -1])
    thigh_to_foot = thigh + calf
    x = 0.1934 * front_sign - 0.213 * (thigh.sin() + thigh_to_foot.sin())
    y_before_hip = 0.0955 * side_sign
    z_before_hip = -0.213 * (thigh.cos() + thigh_to_foot.cos())
    y = 0.0465 * side_sign + y_before_hip * hip.cos() - z_before_hip * hip.sin()
    z = y_before_hip * hip.sin() + z_before_hip * hip.cos()
    return torch.stack((x, y, z), dim=-1)
