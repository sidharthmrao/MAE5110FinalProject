"""Joint policy with supervised force and planar-velocity estimates."""

import torch
import torch.nn.functional as F

from .actor import Actor
from .utils import create_MLP


class EstimatorActor(Actor):
    """Predict privileged quantities from proprioception before acting.

    The first four estimates are foot forces divided by body weight; the last
    two are body-frame forward and lateral velocity in m/s.  The policy only
    receives predictions, including during training.
    """

    def __init__(
        self,
        num_obs,
        num_actions,
        hidden_dims,
        estimator_obs_start,
        estimator_hidden_dims=(128, 128),
        estimator_loss_weight=0.5,
        activation="elu",
        **kwargs,
    ):
        super().__init__(
            num_obs,
            num_actions,
            hidden_dims=hidden_dims,
            activation=activation,
            **kwargs,
        )
        if not 0 <= estimator_obs_start < num_obs:
            raise ValueError("estimator_obs_start must index the actor observation")
        self.estimator_obs_start = estimator_obs_start
        self.estimator_loss_weight = estimator_loss_weight
        self.estimator = create_MLP(
            num_obs - estimator_obs_start, 6, estimator_hidden_dims, activation
        )
        self.NN = create_MLP(num_obs + 6, num_actions, hidden_dims, activation)

    def estimate(self, observations):
        prediction = self.estimator(observations[..., self.estimator_obs_start :])
        forces = F.softplus(prediction[..., :4])
        return torch.cat((forces, prediction[..., 4:]), dim=-1)

    def act_inference(self, observations):
        if self._normalize_obs:
            with torch.no_grad():
                observations = self.obs_rms(observations)
        estimates = self.estimate(observations).detach()
        return self.NN(torch.cat((observations, estimates), dim=-1))

    def auxiliary_loss(self, observations, targets):
        if targets.shape[-1] != 6:
            raise ValueError("Expected four foot forces and two planar velocities")
        estimates = self.estimate(observations)
        force_loss = F.smooth_l1_loss(
            estimates[..., :4] / 0.25, targets[..., :4].clamp(0, 2) / 0.25
        )
        velocity_loss = F.smooth_l1_loss(
            estimates[..., 4:] / 0.5, targets[..., 4:] / 0.5
        )
        return self.estimator_loss_weight * (force_loss + velocity_loss)
