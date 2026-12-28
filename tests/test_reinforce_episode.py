"""The trainer must use each new observation and respect either end flag."""

import math
from unittest.mock import patch

import pytest
import torch
from torch.distributions import Categorical

from tests.conftest import ScriptedEnv


@pytest.mark.usefixtures("fixed_rng")
class TestTrainingEpisode:
    @pytest.mark.parametrize("truncate", [False, True], ids=["terminated", "truncated"])
    def test_episode_boundaries_and_metrics(self, truncate: bool) -> None:
        env = ScriptedEnv((1.0, -2.0, 4.0), truncate_on_completion=truncate)
        metrics = env.trainer().train(final_eval=False).episodes[0]
        assert len(env.action_history) == 1
        assert len(env.action_history[0]) == 3
        assert metrics.steps == 3
        assert metrics.episode == 0
        assert metrics.total_reward == 3.0

    def test_uses_each_observation(self) -> None:
        trainer = ScriptedEnv((0.0, 1.0, 2.0)).trainer()
        with patch.object(
            trainer._network, "forward", wraps=trainer._network.forward
        ) as forward:
            trainer._run_episode(0)
        observations = [call.args[0].tolist() for call in forward.call_args_list]
        assert observations == [[[0.0]], [[1.0]], [[2.0]]]

    def test_passes_sampled_actions_to_env(self) -> None:
        env = ScriptedEnv((0.0, 1.0))
        draws = [torch.tensor([1]), torch.tensor([0])]
        with patch.object(Categorical, "sample", side_effect=draws) as sample:
            env.trainer()._run_episode(0)
        assert sample.call_count == 2
        assert env.action_history == [[1, 0]]

    def test_mean_entropy_across_steps(self) -> None:
        trainer = ScriptedEnv((1.0, 0.0)).trainer()
        outputs = [
            torch.tensor([[0.5, 0.5]], requires_grad=True),
            torch.tensor([[0.75, 0.25]], requires_grad=True),
        ]
        with patch.object(trainer._network, "forward", side_effect=outputs):
            metrics = trainer.train(final_eval=False).episodes[0]
        uniform_entropy = math.log(2)
        biased_entropy = -0.75 * math.log(0.75) - 0.25 * math.log(0.25)
        assert metrics.entropy == pytest.approx((uniform_entropy + biased_entropy) / 2)


class TestScriptedEnv:
    @pytest.mark.parametrize("truncate", [False, True])
    def test_replays_rewards_and_restarts_step_count(self, truncate: bool) -> None:
        env = ScriptedEnv((1.0, 2.0), (3.0,), truncate_on_completion=truncate)
        initial, _ = env.reset()
        assert initial.tolist() == [0.0]

        observation, reward, terminated, truncated, _ = env.step(1)
        assert observation.tolist() == [1.0]
        assert reward == 1.0
        assert not terminated
        assert not truncated

        observation, reward, terminated, truncated, _ = env.step(0)
        assert observation.tolist() == [2.0]
        assert reward == 2.0
        assert terminated == (not truncate)
        assert truncated is truncate

        initial, _ = env.reset()
        assert initial.tolist() == [0.0]
        observation, reward, _, _, _ = env.step(1)
        assert observation.tolist() == [1.0]
        assert reward == 3.0
        assert env.action_history == [[1, 0], [1]]

    def test_rejects_steps_outside_an_episode(self) -> None:
        env = ScriptedEnv((1.0,))
        with pytest.raises(AssertionError, match="reset"):
            env.step(0)
        env.reset()
        env.step(0)
        with pytest.raises(AssertionError, match="Step after episode end"):
            env.step(1)
        with pytest.raises(AssertionError, match="Unexpected reset"):
            env.reset()
