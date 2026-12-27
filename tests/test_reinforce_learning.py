"""Numerical and behavioural checks for a full REINFORCE update."""

import math
from unittest.mock import patch

import pytest
import torch
from torch.distributions import Categorical

from rl_sandbox.training.reinforce import ReinforceTrainer
from rl_sandbox.training.trajectory import ReinforceTrajectory, TrainingDecision
from tests.conftest import ScriptedEnv


@pytest.mark.usefixtures("fixed_rng")
class TestReinforceLearning:
    @pytest.mark.parametrize(
        "rewards, gamma, last_signal",
        [
            ((0.0, 1.0), 0.5, 1 / math.sqrt(2)),
            ((0.0, 0.0, 1.0), 0.5, 5 / math.sqrt(21)),
            ((0.0, 0.0, 1.0), 0.0, 2 / math.sqrt(3)),
        ],
    )
    def test_normalised_policy_loss(
        self, rewards: tuple[float, ...], gamma: float, last_signal: float
    ) -> None:
        trainer = ScriptedEnv(rewards).trainer(gamma=gamma)
        probs = torch.tensor([[0.75, 0.25]], requires_grad=True)
        draws = [torch.tensor([0])] * (len(rewards) - 1) + [torch.tensor([1])]
        with (
            patch.object(trainer._network, "forward", return_value=probs),
            patch.object(Categorical, "sample", side_effect=draws),
        ):
            metrics = trainer._run_episode(0)
        # Standardised returns sum to zero. Only the last draw differs,
        # so the loss reduces to its signal times log(0.75 / 0.25).
        assert metrics.loss == pytest.approx(math.log(3) * last_signal)

    def test_previous_gradients_are_cleared_before_the_next_update(self) -> None:
        trainer = ScriptedEnv((1.0,), (0.0,)).trainer()
        trainer._run_episode(0)
        trainer._run_episode(1)
        # Adam can move weights through momentum even with zero new gradients.
        for param in trainer._network.parameters():
            assert param.grad is not None
            assert torch.count_nonzero(param.grad).item() == 0

    @pytest.mark.parametrize("rewards", [(0.0, 0.0), (1.0, 2.0)])
    def test_constant_returns_have_zero_loss_and_gradient(
        self, rewards: tuple[float, ...]
    ) -> None:
        # With gamma 0.5, rewards [1, 2] give constant nonzero returns [2, 2].
        trainer = ScriptedEnv(rewards).trainer(gamma=0.5)
        metrics = trainer._run_episode(0)
        assert metrics.loss == 0.0
        for param in trainer._network.parameters():
            assert param.grad is not None
            assert torch.count_nonzero(param.grad).item() == 0

    def test_one_step_has_raw_return(self) -> None:
        env = ScriptedEnv((2.0,))
        trainer = env.trainer()
        with torch.no_grad():
            probs = trainer._network(torch.zeros(1, 1))[0]
        metrics = trainer._run_episode(0)
        assert metrics.loss == pytest.approx(
            -2 * math.log(probs[env.actions[0][0]].item())
        )

    def test_one_update_after_each_complete_episode(self) -> None:
        env = ScriptedEnv((1.0, -1.0), (2.0, 1.0, 0.0))
        trainer = env.trainer()
        updates: list[int] = []
        original_step = trainer._optimizer.step

        def record_step() -> None:
            updates.append(len(env.actions[-1]))
            original_step()

        with patch.object(trainer._optimizer, "step", side_effect=record_step):
            trainer._run_episode(0)
            trainer._run_episode(1)
        assert updates == [2, 3]

    @pytest.mark.parametrize("reward", [1.0, -1.0])
    def test_reward_changes_probability_in_expected_direction(
        self, reward: float
    ) -> None:
        env = ScriptedEnv((reward,))
        trainer = env.trainer()
        obs = torch.zeros(1, 1)
        with torch.no_grad():
            before = trainer._network(obs)[0]
        trainer._run_episode(0)
        with torch.no_grad():
            after = trainer._network(obs)[0]
        action = env.actions[0][0]
        assert (after[action] - before[action]).item() * reward > 0

    def test_multi_step_update_changes_weights(self) -> None:
        trainer = ScriptedEnv((0.0, 1.0)).trainer()
        before = [p.detach().clone() for p in trainer._network.parameters()]
        with patch.object(
            Categorical, "sample", side_effect=[torch.tensor([0]), torch.tensor([1])]
        ):
            trainer._run_episode(0)
        assert any(
            not torch.equal(old, new)
            for old, new in zip(before, trainer._network.parameters())
        )


def test_trajectory_keeps_rewards_and_gradients_in_step_order() -> None:
    trajectory = ReinforceTrajectory()
    first = torch.tensor([-0.3], requires_grad=True)
    second = torch.tensor([-0.8], requires_grad=True)
    trajectory.append(TrainingDecision(action=1, log_prob=first, entropy=0.2), 3.0)
    trajectory.append(TrainingDecision(action=0, log_prob=second, entropy=0.6), -1.0)

    assert trajectory.rewards == [3.0, -1.0]
    assert trajectory.total_reward == 2.0
    assert trajectory.mean_entropy == pytest.approx(0.4)
    loss = ReinforceTrainer._compute_loss(
        trajectory.log_probs, torch.tensor([2.0, -1.0])
    )
    loss.backward()
    torch.testing.assert_close(first.grad, torch.tensor([-2.0]))
    torch.testing.assert_close(second.grad, torch.tensor([1.0]))


def test_loss_rejects_missing_returns() -> None:
    with pytest.raises(ValueError):
        ReinforceTrainer._compute_loss([torch.tensor([-0.3])], torch.tensor([]))


@pytest.mark.usefixtures("fixed_rng")
def test_training_decision_keeps_sample_connected_to_network() -> None:
    env = ScriptedEnv((1.0,))
    trainer = env.trainer()
    obs, _ = env.reset()
    decision = trainer._policy.sample_for_training(obs)
    assert env.action_space.contains(decision.action)
    decision.log_prob.backward()
    assert any(
        p.grad is not None and p.grad.any() for p in trainer._network.parameters()
    )
