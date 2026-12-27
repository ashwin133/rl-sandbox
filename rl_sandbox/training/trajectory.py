"""Data kept for one REINFORCE update."""

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class TrainingDecision:
    """A sample whose log probability remains connected to the policy network."""

    action: int
    log_prob: torch.Tensor
    entropy: float


@dataclass(frozen=True, slots=True)
class ReinforceStep:
    """A decision paired with the reward from taking that action."""

    decision: TrainingDecision
    reward: float


@dataclass(slots=True)
class ReinforceTrajectory:
    """Keep steps in order until the trainer backpropagates through this episode."""

    steps: list[ReinforceStep] = field(default_factory=list)

    def append(self, decision: TrainingDecision, reward: float) -> None:
        self.steps.append(ReinforceStep(decision, reward))

    @property
    def rewards(self) -> list[float]:
        return [step.reward for step in self.steps]

    @property
    def log_probs(self) -> list[torch.Tensor]:
        return [step.decision.log_prob for step in self.steps]

    @property
    def total_reward(self) -> float:
        return sum(step.reward for step in self.steps)

    @property
    def mean_entropy(self) -> float:
        if not self.steps:
            return 0.0
        entropies = [step.decision.entropy for step in self.steps]
        return float(np.mean(entropies))
