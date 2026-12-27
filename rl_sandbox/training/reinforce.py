"""REINFORCE (Monte Carlo Policy Gradient) trainer."""

import logging
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import optim

from rl_sandbox.envs.registry import EnvSpec
from rl_sandbox.models.training import (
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

    At each episode:
    1. Run the policy, collecting (log_prob, reward, entropy) at each step
    2. Compute discounted returns G_t for each step
    3. Normalise returns for variance reduction
    4. Loss = -sum(log_prob * normalised_return)
    5. Backprop and update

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

    def train(self) -> TrainingResult:
        """Run the REINFORCE training loop for num_episodes episodes."""
        all_metrics: list[EpisodeMetrics] = []
        evaluations: list[EvalResult] = []
        reward_history: list[float] = []

        for episode_idx in range(self._config.num_episodes):
            metrics: EpisodeMetrics = self._run_episode(episode_idx)
            all_metrics.append(metrics)
            reward_history.append(metrics.total_reward)

            rolling_avg: float = np.mean(
                reward_history[-self._spec.rolling_window :]
            ).item()
            if episode_idx % LOG_INTERVAL_EPISODES == 0:
                logger.info(
                    f"Episode {episode_idx}: reward={metrics.total_reward:.1f}, "
                    f"avg={rolling_avg:.1f}, loss={metrics.loss:.4f}, "
                    f"entropy={metrics.entropy:.3f}"
                )

            episodes_completed: int = episode_idx + 1
            if episodes_completed % EVAL_INTERVAL_EPISODES == 0:
                eval_result: EvalResult = self._evaluate(episode_idx)
                evaluations.append(eval_result)
                logger.info(
                    f"Eval @ ep {episodes_completed}: "
                    f"{eval_result.mean_reward:.1f} ± {eval_result.std_reward:.1f} "
                    f"(over {eval_result.n_episodes} deterministic episodes)"
                )

        final_eval: EvalResult = self._evaluate(self._config.num_episodes - 1)
        evaluations.append(final_eval)
        logger.info(
            f"Final eval: {final_eval.mean_reward:.1f} ± {final_eval.std_reward:.1f} "
            f"(over {final_eval.n_episodes} deterministic episodes)"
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

    def _run_episode(self, episode_idx: int) -> EpisodeMetrics:
        """Run one episode, collect log_probs and rewards, then update."""
        trajectory = ReinforceTrajectory()
        obs, _info = self._env.reset()
        while True:
            decision = self._policy.sample_for_training(obs)
            obs, reward, terminated, truncated, _info = self._env.step(decision.action)
            trajectory.append(decision, float(reward))
            if terminated or truncated:
                break

        returns = self.compute_returns(trajectory.rewards, self._config.gamma)
        normalised_returns = self._normalise_returns(returns)
        loss = self._compute_loss(trajectory.log_probs, normalised_returns)

        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()

        return EpisodeMetrics(
            episode=episode_idx,
            total_reward=trajectory.total_reward,
            steps=len(trajectory.steps),
            loss=loss.item(),
            entropy=trajectory.mean_entropy,
        )

    def _evaluate(self, episode_idx: int) -> EvalResult:
        """Run deterministic (argmax) eval episodes with frozen weights."""
        self._network.eval()
        rewards: list[float] = []
        try:
            for _ in range(EVAL_EPISODE_COUNT):
                obs, _info = self._env.reset()
                done: bool = False
                total_reward: float = 0.0
                while not done:
                    action = self._policy.choose_greedy_action(obs)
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
            n_episodes=EVAL_EPISODE_COUNT,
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
