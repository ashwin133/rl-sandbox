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

    def __init__(self, *episodes: tuple[float, ...], truncate: bool = False) -> None:
        self.observation_space = gym.spaces.Box(0, np.inf, shape=(1,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.episodes = episodes
        self.truncate = truncate
        self.actions: list[list[int]] = []

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        assert len(self.actions) < len(self.episodes), "Unexpected reset"
        self.actions.append([])
        return np.array([0], dtype=np.float32), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.action_space.contains(action)
        rewards = self.episodes[len(self.actions) - 1]
        actions = self.actions[-1]
        assert len(actions) < len(rewards), "Step after episode end"
        reward = rewards[len(actions)]
        actions.append(action)
        done = len(actions) == len(rewards)
        obs = np.array([len(actions)], dtype=np.float32)
        return obs, reward, done and not self.truncate, done and self.truncate, {}

    def trainer(
        self,
        *,
        count: int = 1,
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
        config = TrainingConfig(num_episodes=count, hidden_size=4, gamma=gamma)
        return ReinforceTrainer(self, config, spec)


@pytest.fixture
def fixed_rng() -> Iterator[None]:
    """Keep the trainer's CPU sampling repeatable without changing other tests."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield
