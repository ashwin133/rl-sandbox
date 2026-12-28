"""Evaluation must measure the policy without training it."""

import math
from unittest.mock import patch

import pytest
import torch
from torch.distributions import Categorical

from tests.conftest import ScriptedEnv


@pytest.mark.usefixtures("fixed_rng")
class TestReinforceEvaluation:
    def test_takes_argmax_on_each_step(self) -> None:
        episodes = [(0.0, 1.0)] * 5
        env = ScriptedEnv(*episodes)
        trainer = env.trainer()
        outputs = [torch.tensor([[0.2, 0.8]]), torch.tensor([[0.6, 0.4]])] * 5
        with (
            patch.object(trainer._network, "forward", side_effect=outputs),
            patch.object(
                Categorical, "sample", side_effect=AssertionError("Unexpected sampling")
            ),
        ):
            trainer._evaluate(0)
        assert env.action_history == [[1, 0]] * 5

    def test_weights_and_optimizer_stay_frozen(self) -> None:
        training_episode = (1.0,)
        evaluation_episodes = [(1.0,)] * 5
        trainer = ScriptedEnv(training_episode, *evaluation_episodes).trainer()
        trainer.train(final_eval=False)
        before = {
            name: weight.clone()
            for name, weight in trainer._network.state_dict().items()
        }
        with patch.object(
            trainer._optimizer, "step", wraps=trainer._optimizer.step
        ) as step:
            trainer._evaluate(0)
        step.assert_not_called()
        for key, weight in trainer._network.state_dict().items():
            assert torch.equal(weight, before[key])

    def test_eval_mode_without_gradients(self) -> None:
        evaluation_episodes = [(1.0,)] * 5
        trainer = ScriptedEnv(*evaluation_episodes).trainer()
        forward = trainer._network.forward

        def check_forward(obs: torch.Tensor) -> torch.Tensor:
            assert not trainer._network.training
            assert not torch.is_grad_enabled()
            return forward(obs)

        with patch.object(
            trainer._network, "forward", side_effect=check_forward
        ) as calls:
            trainer._evaluate(0)
        assert calls.call_count == 5
        assert trainer._network.training

    def test_restores_training_mode_on_error(self) -> None:
        env = ScriptedEnv((1.0,))
        trainer = env.trainer()
        with patch.object(env, "step", side_effect=RuntimeError("step failed")):
            with pytest.raises(RuntimeError, match="step failed"):
                trainer._evaluate(0)
        assert trainer._network.training

    def test_statistics_use_episode_totals_and_population_std(self) -> None:
        # Episode totals are 1, 2, 3, 4 and 5.
        episodes = [(0.5, 0.5), (0.5, 1.5), (0.5, 2.5), (0.5, 3.5), (0.5, 4.5)]
        env = ScriptedEnv(*episodes, truncate_on_completion=True)
        result = env.trainer()._evaluate(7)
        assert result.episode == 7
        assert result.n_episodes == 5
        assert result.mean_reward == 3.0
        assert result.std_reward == pytest.approx(math.sqrt(2))
