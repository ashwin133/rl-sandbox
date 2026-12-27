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
        env = ScriptedEnv((1.0, -2.0, 4.0), truncate=truncate)
        metrics = env.trainer()._run_episode(7)
        assert len(env.actions) == 1
        assert len(env.actions[0]) == metrics.steps == 3
        assert metrics.episode == 7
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
        assert env.actions == [[1, 0]]

    def test_mean_entropy_across_steps(self) -> None:
        trainer = ScriptedEnv((1.0, 0.0)).trainer()
        outputs = [torch.tensor([[p, 1 - p]], requires_grad=True) for p in (0.5, 0.75)]
        with patch.object(trainer._network, "forward", side_effect=outputs):
            metrics = trainer._run_episode(0)
        biased = -0.75 * math.log(0.75) - 0.25 * math.log(0.25)
        assert metrics.entropy == pytest.approx((math.log(2) + biased) / 2)
