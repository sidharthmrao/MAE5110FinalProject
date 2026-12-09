"""Actor with supervised velocity and foot-force estimates."""

import torch
import torch.nn.functional as F

from .actor import Actor
from .utils import create_MLP


class EstimatedStateActor(Actor):
    def __init__(
        self,
        num_obs,
        num_actions,
        hidden_dims,
        activation="elu",
        estimator_hidden_dims=(128, 64),
        estimate_state=True,
        **kwargs,
    ):
        super().__init__(
            num_obs, num_actions, hidden_dims, activation=activation, **kwargs
        )
        self.velocity_estimator = create_MLP(
            num_obs, 2, estimator_hidden_dims, activation
        )
        self.grf_estimator = create_MLP(num_obs, 4, estimator_hidden_dims, activation)
        with torch.no_grad():
            self.grf_estimator[-1].bias.fill_(-2.0)
        self.NN = create_MLP(num_obs + 6, num_actions, hidden_dims, activation)
        self.latest_grf = None

    def estimate(self, observations):
        if self._normalize_obs:
            with torch.no_grad():
                observations = self.obs_rms(observations)
        velocity = self.velocity_estimator(observations)
        grf = F.softplus(self.grf_estimator(observations))
        return velocity, grf

    def act_inference(self, observations):
        velocity, grf = self.estimate(observations)
        self.latest_grf = grf.detach()
        if self._normalize_obs:
            with torch.no_grad():
                observations = self.obs_rms(observations)
        return self.NN(torch.cat((observations, velocity, grf), dim=-1))
