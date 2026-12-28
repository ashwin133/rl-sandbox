"""Public REINFORCE decision notifications across training and evaluation."""

from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest
import torch

from rl_sandbox.envs.registry import SUPPORTED_ENVS
from rl_sandbox.models.training import PolicyDecision, TrainingConfig
from rl_sandbox.training.reinforce import ReinforceTrainer
from tests.conftest import ScriptedEnv


@pytest.mark.usefixtures("fixed_rng")
def test_reports_each_original_decision_before_step() -> None:
    env = ScriptedEnv((1.0, -1.0), (0.0,), (1.0,))
    trainer = env.trainer()
    forward = trainer._network.forward
    outputs: list[np.ndarray] = []
    decisions: list[PolicyDecision] = []

    def record_forward(obs: torch.Tensor) -> torch.Tensor:
        probs = forward(obs)
        outputs.append(probs[0].detach().numpy().copy())
        return probs

    def observe(decision: PolicyDecision) -> None:
        completed_steps = sum(len(actions) for actions in env.action_history)
        assert len(decisions) == completed_steps
        np.testing.assert_array_equal(decision.observation, [env.step_idx])
        decisions.append(decision)

    with patch.object(trainer._network, "forward", side_effect=record_forward):
        trainer.train(eval_interval=1, eval_episodes=1, on_decision=observe)

    assert len(outputs) == len(decisions) == 4
    actions = [action for episode in env.action_history for action in episode]
    assert [decision.action for decision in decisions] == actions
    for decision, probs in zip(decisions, outputs, strict=True):
        np.testing.assert_array_equal(decision.probs, probs)
    periodic, final = decisions[2:]
    assert periodic.action == periodic.probs.argmax()
    assert final.action == final.probs.argmax()


def test_mutating_callback_data_cannot_change_learning() -> None:
    def overwrite(decision: PolicyDecision) -> None:
        decision.probs.fill(0)
        decision.observation.fill(-1)

    episodes = [(1.0, -1.0), (2.0, 1.0)]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        baseline_env = ScriptedEnv(*episodes)
        baseline = baseline_env.trainer(count=2)
        expected = baseline.train(final_eval=False)

        torch.random.default_generator.manual_seed(42)
        observed_env = ScriptedEnv(*episodes)
        observed = observed_env.trainer(count=2)
        actual = observed.train(final_eval=False, on_decision=overwrite)

    assert observed_env.action_history == baseline_env.action_history
    assert actual == expected
    for name, weight in baseline._network.state_dict().items():
        assert torch.equal(weight, observed._network.state_dict()[name])


def test_no_snapshot_without_a_callback() -> None:
    trainer = ScriptedEnv((1.0,), (0.0,)).trainer()
    with patch("rl_sandbox.policy.reinforce.PolicyDecision") as snapshot:
        trainer.train(eval_episodes=1)
    snapshot.assert_not_called()


def test_callback_failure_prevents_step_and_restores_train_mode() -> None:
    env = ScriptedEnv((1.0,), (0.0,))
    trainer = env.trainer()

    def fail_during_evaluation(decision: PolicyDecision) -> None:
        if env.episode_idx == 1:
            raise RuntimeError("observer failed")

    with pytest.raises(RuntimeError, match="observer failed"):
        trainer.train(eval_episodes=1, on_decision=fail_during_evaluation)
    assert env.action_history[1] == []
    assert trainer._network.training


@pytest.mark.usefixtures("fixed_rng")
def test_cartpole_callback_is_scoped_to_one_train_call() -> None:
    with gym.make("CartPole-v1", max_episode_steps=3) as env:
        trainer = ReinforceTrainer(
            env, TrainingConfig(num_episodes=1), SUPPORTED_ENVS["CartPole-v1"]
        )
        decisions: list[PolicyDecision] = []
        trainer.train(on_decision=decisions.append, eval_episodes=1)
        trainer.train(final_eval=False)

    assert len(decisions) == 6
    for decision in decisions:
        assert decision.observation.shape == (4,)
        assert decision.probs.shape == (2,)
        assert decision.probs.sum() == pytest.approx(1)
