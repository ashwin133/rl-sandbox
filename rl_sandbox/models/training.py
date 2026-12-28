"""Training configuration, episode identity and results."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from rl_sandbox.envs.registry import EnvSpec


@dataclass(frozen=True)
class EpisodeContext:
    """Identity supplied as Gymnasium reset option `episode_context`.

    Indices start at zero. Evaluation games refer to the training episode
    just completed and count from zero within each batch. The final batch
    is distinct even when periodic evaluation ran at the same index.
    """

    mode: Literal["training", "evaluation"]
    episode_idx: int
    evaluation_idx: int | None = None
    is_final: bool = False


@dataclass(frozen=True, eq=False)
class PolicyDecision:
    """Snapshot taken just before the environment receives the selected action.

    The observer owns both NumPy arrays. The observation keeps its original
    shape and probs contains one entry per action, without a batch dimension.
    """

    observation: np.ndarray
    probs: np.ndarray
    action: int


DecisionCallback = Callable[[PolicyDecision], None]


class TrainingConfig(BaseModel):
    """Algorithm hyperparameters for a training run (env-agnostic)."""

    num_episodes: int = 1000
    episodes_per_batch: int = Field(default=1, strict=True, ge=1)
    gamma: float = 0.99
    learning_rate: float = 1e-3
    hidden_size: int = 128


class EpisodeMetrics(BaseModel):
    """Metrics from a single training episode."""

    episode: int
    total_reward: float
    steps: int
    loss: float | None
    entropy: float | None = None


class EvalResult(BaseModel):
    """Aggregate result of a deterministic evaluation pass."""

    episode: int
    mean_reward: float
    std_reward: float
    n_episodes: int
    is_final: bool = False


class TrainingResult(BaseModel):
    """Result of a complete training run.

    Embeds the EnvSpec it was trained against, so a serialised result is
    self-describing without needing the registry.
    """

    episodes: list[EpisodeMetrics]
    config: TrainingConfig
    env_spec: EnvSpec
    final_avg_reward: float
    solved: bool
    evaluations: list[EvalResult] = []
