"""Small, bounded Gymnasium episodes for trainer regression tests."""

from collections.abc import Iterator
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from rl_sandbox.envs.registry import EnvSpec
from rl_sandbox.models.training import TrainingConfig
from rl_sandbox.training.reinforce import ReinforceTrainer


class ScriptedEnv(gym.Env):
    """Play one reward sequence per reset and record the actions received."""

    def __init__(
        self, *scripted_rewards: tuple[float, ...], truncate_on_completion: bool = False
    ) -> None:
        self.observation_space = gym.spaces.Box(0, np.inf, shape=(1,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.scripted_rewards = scripted_rewards
        self.truncate_on_completion = truncate_on_completion
        self.reset_options: list[dict[str, Any]] = []
        self.action_history: list[list[int]] = []
        self.episode_idx = -1  # The first reset starts episode zero.
        self.step_idx = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        next_episode = self.episode_idx + 1
        assert next_episode < len(self.scripted_rewards), "Unexpected reset"

        self.episode_idx = next_episode
        self.step_idx = 0
        self.reset_options.append(options or {})
        self.action_history.append([])
        return np.array([0], dtype=np.float32), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Replay the next reward. The observation counts completed steps."""
        assert self.episode_idx >= 0, "Call reset before step"
        assert self.action_space.contains(action), f"Invalid action: {action}"

        episode_rewards = self.scripted_rewards[self.episode_idx]
        assert self.step_idx < len(episode_rewards), "Step after episode end"

        reward = episode_rewards[self.step_idx]
        self.action_history[self.episode_idx].append(action)
        self.step_idx += 1

        episode_finished = self.step_idx == len(episode_rewards)
        terminated = episode_finished and not self.truncate_on_completion
        truncated = episode_finished and self.truncate_on_completion
        observation = np.array([self.step_idx], dtype=np.float32)
        return observation, reward, terminated, truncated, {}

    def trainer(
        self,
        *,
        count: int = 1,
        episodes_per_batch: int = 1,
        window: int = 100,
        threshold: float = 10,
        gamma: float = 0.5,
    ) -> ReinforceTrainer:
        spec = EnvSpec(
            env_id="Scripted-v0",
            physics_tick_s=1.0,
            rolling_window=window,
            solved_reward_threshold=threshold,
        )
        config = TrainingConfig(
            num_episodes=count,
            episodes_per_batch=episodes_per_batch,
            hidden_size=4,
            gamma=gamma,
        )
        return ReinforceTrainer(self, config, spec)


@pytest.fixture
def fixed_rng() -> Iterator[None]:
    """Keep the trainer's CPU sampling repeatable without changing other tests."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield
