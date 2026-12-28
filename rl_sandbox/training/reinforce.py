"""REINFORCE (Monte Carlo Policy Gradient) trainer."""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import optim

from rl_sandbox.envs.registry import EnvSpec
from rl_sandbox.models.training import (
    DecisionCallback,
    EpisodeContext,
    EpisodeMetrics,
    EvalResult,
    TrainingConfig,
    TrainingResult,
)
from rl_sandbox.policy.reinforce import ReinforcePolicy
from rl_sandbox.training.base import BaseTrainer
from rl_sandbox.training.checkpoint import (
    ALGORITHM_REINFORCE,
    Checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from rl_sandbox.training.networks import PolicyNetwork
from rl_sandbox.training.trajectory import ReinforceTrajectory

logger = logging.getLogger(__name__)

LOG_INTERVAL_EPISODES = 50
EVAL_INTERVAL_EPISODES = 50
EVAL_EPISODE_COUNT = 5


class ReinforceTrainer(BaseTrainer):
    """Trains a policy network using the REINFORCE algorithm.

    Collect complete episodes under one policy. Discount within each
    episode, normalise across all steps in the batch and update once
    using the mean of the episode losses.

    Periodically runs deterministic (argmax) evaluation passes to give a
    cleaner learning signal than the noisy training rewards.

    Env-specific parameters (solved threshold, rolling window) come from
    the EnvSpec — same trainer works on any discrete-action gym env.
    """

    def __init__(self, env: gym.Env, config: TrainingConfig, spec: EnvSpec) -> None:
        super().__init__(env, config)
        self._spec: EnvSpec = spec
        obs_size: int = int(np.prod(env.observation_space.shape))  # type: ignore[arg-type]
        action_size: int = int(env.action_space.n)  # type: ignore[attr-defined]
        self._obs_size: int = obs_size
        self._action_size: int = action_size
        self._network: PolicyNetwork = PolicyNetwork(
            obs_size=obs_size,
            action_size=action_size,
            hidden_size=config.hidden_size,
        )
        self._policy = ReinforcePolicy(self._network)
        self._optimizer: optim.Adam = optim.Adam(
            self._network.parameters(), lr=config.learning_rate
        )

    def train(
        self,
        *,
        eval_interval: int | None = EVAL_INTERVAL_EPISODES,
        eval_episodes: int = EVAL_EPISODE_COUNT,
        final_eval: bool = True,
        reset_options: Mapping[str, Any] | None = None,
        on_decision: DecisionCallback | None = None,
    ) -> TrainingResult:
        """Train with optional periodic and final greedy evaluation batches.

        Set eval_interval to None to skip periodic evaluation. The final
        batch runs independently, even at an interval boundary. Each reset
        gets a fresh options dictionary with the trainer's episode_context.

        Periodic evaluation inside a batch uses the last updated policy.
        The final partial batch is trained before final evaluation.

        When supplied, on_decision runs synchronously before each training
        and evaluation step. Exceptions propagate before the action is applied.
        Omit it to skip copying observations and probabilities.
        """
        if self._config.num_episodes < 1:
            raise ValueError("num_episodes must be positive")
        if eval_interval is not None and (
            type(eval_interval) is not int or eval_interval < 1
        ):
            raise ValueError("eval_interval must be a positive integer or None")
        if type(eval_episodes) is not int or eval_episodes < 1:
            raise ValueError("eval_episodes must be a positive integer")

        all_metrics: list[EpisodeMetrics] = []
        evaluations: list[EvalResult] = []
        reward_history: list[float] = []
        batch: list[ReinforceTrajectory] = []

        for episode_idx in range(self._config.num_episodes):
            episodes_completed = episode_idx + 1
            trajectory = self._run_episode(
                episode_idx, reset_options=reset_options, on_decision=on_decision
            )
            batch.append(trajectory)
            if (
                len(batch) == self._config.episodes_per_batch
                or episodes_completed == self._config.num_episodes
            ):
                losses = self._update_batch(batch)
                for episode, loss in zip(batch, losses, strict=True):
                    metrics = EpisodeMetrics(
                        episode=len(all_metrics),
                        total_reward=episode.total_reward,
                        steps=len(episode.steps),
                        loss=loss,
                        entropy=episode.mean_entropy,
                    )
                    all_metrics.append(metrics)
                    reward_history.append(metrics.total_reward)
                    self._log_episode(metrics, reward_history)
                batch.clear()

            if eval_interval is not None and episodes_completed % eval_interval == 0:
                eval_result = self._evaluate(
                    episode_idx,
                    eval_episodes=eval_episodes,
                    reset_options=reset_options,
                    on_decision=on_decision,
                )
                evaluations.append(eval_result)
                logger.info(
                    f"Eval @ ep {episodes_completed}: "
                    f"{eval_result.mean_reward:.1f} ± {eval_result.std_reward:.1f} "
                    f"(over {eval_result.n_episodes} deterministic episodes)"
                )

        if final_eval:
            final_result = self._evaluate(
                self._config.num_episodes - 1,
                eval_episodes=eval_episodes,
                is_final=True,
                reset_options=reset_options,
                on_decision=on_decision,
            )
            evaluations.append(final_result)
            logger.info(
                f"Final eval: {final_result.mean_reward:.1f} ± {final_result.std_reward:.1f} "
                f"(over {final_result.n_episodes} deterministic episodes)"
            )

        final_avg: float = np.mean(reward_history[-self._spec.rolling_window :]).item()
        return TrainingResult(
            episodes=all_metrics,
            config=self._config,
            env_spec=self._spec,
            final_avg_reward=final_avg,
            solved=final_avg >= self._spec.solved_reward_threshold,
            evaluations=evaluations,
        )

    def _log_episode(
        self, metrics: EpisodeMetrics, reward_history: list[float]
    ) -> None:
        episodes_completed = metrics.episode + 1
        if episodes_completed != 1 and episodes_completed % LOG_INTERVAL_EPISODES:
            return
        rolling_avg = np.mean(reward_history[-self._spec.rolling_window :])
        logger.info(
            "Episode %d: reward=%.1f, avg=%.1f, loss=%.4f, entropy=%.3f",
            episodes_completed,
            metrics.total_reward,
            rolling_avg,
            metrics.loss,
            metrics.entropy,
        )

    def _run_episode(
        self,
        episode_idx: int,
        *,
        reset_options: Mapping[str, Any] | None = None,
        on_decision: DecisionCallback | None = None,
    ) -> ReinforceTrajectory:
        """Collect one complete episode without changing the policy."""
        trajectory = ReinforceTrajectory()
        context = EpisodeContext(mode="training", episode_idx=episode_idx)
        options = dict(reset_options or {})
        options["episode_context"] = context
        obs, _info = self._env.reset(options=options)
        while True:
            decision = self._policy.sample_for_training(obs, on_decision=on_decision)
            obs, reward, terminated, truncated, _info = self._env.step(decision.action)
            trajectory.append(decision, float(reward))
            if terminated or truncated:
                break

        return trajectory

    def _update_batch(self, batch: list[ReinforceTrajectory]) -> list[float]:
        """Update once and return each episode's loss for the training metrics."""
        returns: list[float] = []
        for episode in batch:
            returns.extend(self.compute_returns(episode.rewards, self._config.gamma))

        lengths = [len(episode.steps) for episode in batch]
        weights = self._normalise_returns(returns).split(lengths)
        losses = [
            self._compute_loss(episode.log_probs, episode_weights)
            for episode, episode_weights in zip(batch, weights, strict=True)
        ]

        self._optimizer.zero_grad()
        batch_loss = torch.stack(losses).mean()
        batch_loss.backward()
        self._optimizer.step()
        return [loss.item() for loss in losses]

    def _evaluate(
        self,
        episode_idx: int,
        *,
        eval_episodes: int = EVAL_EPISODE_COUNT,
        is_final: bool = False,
        reset_options: Mapping[str, Any] | None = None,
        on_decision: DecisionCallback | None = None,
    ) -> EvalResult:
        """Run deterministic (argmax) eval episodes with frozen weights."""
        self._network.eval()
        rewards: list[float] = []
        try:
            for evaluation_idx in range(eval_episodes):
                context = EpisodeContext(
                    mode="evaluation",
                    episode_idx=episode_idx,
                    evaluation_idx=evaluation_idx,
                    is_final=is_final,
                )
                options = dict(reset_options or {})
                options["episode_context"] = context
                obs, _info = self._env.reset(options=options)
                done: bool = False
                total_reward: float = 0.0
                while not done:
                    action = self._policy.choose_greedy_action(
                        obs, on_decision=on_decision
                    )
                    obs, reward, terminated, truncated, _info = self._env.step(action)
                    done = terminated or truncated
                    total_reward += float(reward)
                rewards.append(total_reward)
        finally:
            self._network.train()
        return EvalResult(
            episode=episode_idx,
            mean_reward=float(np.mean(rewards)),
            std_reward=float(np.std(rewards)),
            n_episodes=eval_episodes,
            is_final=is_final,
        )

    @staticmethod
    def compute_returns(rewards: list[float], gamma: float) -> list[float]:
        """Compute discounted returns G_t for each timestep.

        G_t = r_{t+1} + gamma * G_{t+1}, computed backwards for efficiency.
        """
        returns: list[float] = []
        discounted_return = 0.0
        for reward in reversed(rewards):
            discounted_return = reward + gamma * discounted_return
            returns.append(discounted_return)
        returns.reverse()
        return returns

    @staticmethod
    def _normalise_returns(returns: list[float]) -> torch.Tensor:
        """Keep single-step returns intact because sample deviation is undefined."""
        values = torch.tensor(returns, dtype=torch.float32)
        if len(values) <= 1:
            return values
        centred_returns = values - values.mean()
        # Constant returns have zero standard deviation.
        return centred_returns / (values.std() + 1e-8)

    @staticmethod
    def _compute_loss(
        log_probs: list[torch.Tensor], normalised_returns: torch.Tensor
    ) -> torch.Tensor:
        """Weight each sampled action's log probability by its normalised return."""
        loss = torch.zeros(1)
        for log_prob, normalised_return in zip(
            log_probs, normalised_returns, strict=True
        ):
            loss = loss - log_prob * normalised_return
        return loss

    def save_model(self, path: Path) -> None:
        """Save weights + algorithm + env identity in a self-describing checkpoint."""
        checkpoint: Checkpoint = Checkpoint(
            state_dict=dict(self._network.state_dict()),
            algorithm=ALGORITHM_REINFORCE,
            env_id=self._spec.env_id,
            obs_size=self._obs_size,
            action_size=self._action_size,
            hidden_size=self._config.hidden_size,
        )
        save_checkpoint(checkpoint, path)

    def load_model(self, path: Path) -> None:
        """Load policy network weights from a self-describing checkpoint."""
        checkpoint = load_checkpoint(path, ALGORITHM_REINFORCE, self._spec.env_id)
        self._network.load_state_dict(checkpoint.state_dict)
