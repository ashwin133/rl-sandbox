"""REINFORCE action selection for training, simulation and evaluation."""

from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from rl_sandbox.models.training import DecisionCallback, PolicyDecision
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

    @staticmethod
    def _snapshot(
        observation: np.ndarray, probs: torch.Tensor, action: int
    ) -> PolicyDecision:
        return PolicyDecision(
            observation=observation.copy(),
            probs=probs[0].detach().cpu().numpy().copy(),
            action=action,
        )

    def sample_for_training(
        self, observation: np.ndarray, *, on_decision: DecisionCallback | None = None
    ) -> TrainingDecision:
        """Sample an action and keep its log probability for backpropagation."""
        probs = self._probabilities(observation)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        decision = TrainingDecision(
            action=int(action.item()),
            log_prob=dist.log_prob(action),
            entropy=dist.entropy().item(),
        )
        if on_decision is not None:
            on_decision(self._snapshot(observation, probs, decision.action))
        return decision

    def choose_action(self, action_space: spaces.Space, observation: np.ndarray) -> int:
        """Sample an action during simulation."""
        with torch.no_grad():
            probs = self._probabilities(observation)
            dist = torch.distributions.Categorical(probs)
            return int(dist.sample().item())

    def choose_greedy_action(
        self, observation: np.ndarray, *, on_decision: DecisionCallback | None = None
    ) -> int:
        """Select the most probable action during deterministic evaluation."""
        with torch.no_grad():
            probs = self._probabilities(observation)
            action = int(probs.argmax(dim=-1).item())
        if on_decision is not None:
            on_decision(self._snapshot(observation, probs, action))
        return action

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
