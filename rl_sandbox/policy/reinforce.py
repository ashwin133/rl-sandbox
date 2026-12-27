"""REINFORCE action selection for training, simulation and evaluation."""

from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from rl_sandbox.policy.base import BaseActionPolicy
from rl_sandbox.training.checkpoint import ALGORITHM_REINFORCE, load_checkpoint
from rl_sandbox.training.networks import PolicyNetwork
from rl_sandbox.training.trajectory import TrainingDecision


class ReinforcePolicy(BaseActionPolicy):
    """Use the same network for sampled and greedy actions."""

    def __init__(self, network: PolicyNetwork) -> None:
        self._network: PolicyNetwork = network

    def _probabilities(self, observation: np.ndarray) -> torch.Tensor:
        obs = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)
        return self._network(obs)

    def sample_for_training(self, observation: np.ndarray) -> TrainingDecision:
        """Sample an action and keep its log probability for backpropagation."""
        probabilities = self._probabilities(observation)
        distribution = torch.distributions.Categorical(probabilities)
        action = distribution.sample()
        return TrainingDecision(
            action=int(action.item()),
            log_prob=distribution.log_prob(action),
            entropy=distribution.entropy().item(),
        )

    def choose_action(self, action_space: spaces.Space, observation: np.ndarray) -> int:
        """Sample an action during simulation."""
        with torch.no_grad():
            probabilities = self._probabilities(observation)
            distribution = torch.distributions.Categorical(probabilities)
            return int(distribution.sample().item())

    def choose_greedy_action(self, observation: np.ndarray) -> int:
        """Select the most probable action during deterministic evaluation."""
        with torch.no_grad():
            probabilities = self._probabilities(observation)
            return int(probabilities.argmax(dim=-1).item())

    @classmethod
    def load(cls, path: Path, expected_env_id: str) -> "ReinforcePolicy":
        """Load a trained policy from disk; raise if algorithm or env_id mismatch."""
        checkpoint = load_checkpoint(path, ALGORITHM_REINFORCE, expected_env_id)
        network: PolicyNetwork = PolicyNetwork(
            obs_size=checkpoint.obs_size,
            action_size=checkpoint.action_size,
            hidden_size=checkpoint.hidden_size,
        )
        network.load_state_dict(checkpoint.state_dict)
        network.eval()
        return cls(network=network)
