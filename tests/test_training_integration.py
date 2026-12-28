"""Integration tests for training pipeline."""

from pathlib import Path

import gymnasium as gym
import pytest
import torch

from rl_sandbox.envs.registry import SUPPORTED_ENVS, EnvSpec
from rl_sandbox.models.training import TrainingConfig
from rl_sandbox.policy.reinforce import ReinforcePolicy
from rl_sandbox.training.reinforce import ReinforceTrainer
from tests.conftest import ScriptedEnv

CARTPOLE_SPEC: EnvSpec = SUPPORTED_ENVS["CartPole-v1"]


class TestReinforceIntegration:
    """Integration test: train REINFORCE, save, load, run in env."""

    @pytest.mark.usefixtures("fixed_rng")
    def test_warm_start_preserves_predictions_and_can_learn(
        self, tmp_path: Path
    ) -> None:
        original = ScriptedEnv((1.0,)).trainer()
        original.train(final_eval=False)
        path = tmp_path / "warm.pt"
        original.save_model(path)
        restored = ScriptedEnv((-1.0,)).trainer()
        restored.load_model(path)
        observations = torch.tensor([[0.0], [1.0], [2.0]])
        with torch.no_grad():
            expected = original._network(observations)
            torch.testing.assert_close(restored._network(observations), expected)
        restored.train(final_eval=False)
        with torch.no_grad():
            assert not torch.equal(restored._network(observations), expected)

    def test_train_save_load_run(self, tmp_path: Path) -> None:
        env: gym.Env = gym.make("CartPole-v1")
        config: TrainingConfig = TrainingConfig(num_episodes=10, learning_rate=1e-3)
        trainer: ReinforceTrainer = ReinforceTrainer(
            env=env, config=config, spec=CARTPOLE_SPEC
        )
        result = trainer.train()
        assert len(result.episodes) == 10

        model_path = tmp_path / "reinforce.pt"
        trainer.save_model(model_path)

        policy: ReinforcePolicy = ReinforcePolicy.load(
            model_path, expected_env_id="CartPole-v1"
        )
        obs, _info = env.reset(seed=42)
        inputs = torch.as_tensor(obs).unsqueeze(0)
        with torch.no_grad():
            torch.testing.assert_close(
                policy._network(inputs), trainer._network(inputs)
            )
        for _ in range(10):
            action: int = policy.choose_action(env.action_space, obs)
            assert env.action_space.contains(action)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()
        env.close()
