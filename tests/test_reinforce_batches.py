"""Check the return weights and update boundaries through the public trainer."""

import math
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError
from torch.distributions import Categorical

from rl_sandbox.models.training import TrainingConfig
from tests.conftest import ScriptedEnv


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_invalid_batch_size(invalid: object) -> None:
    with pytest.raises(ValidationError, match="episodes_per_batch"):
        TrainingConfig.model_validate({"episodes_per_batch": invalid})


def test_discount_stops_at_reset_but_normalisation_spans_episodes() -> None:
    env = ScriptedEnv((0.0, 2.0), (3.0,))
    trainer = env.trainer(count=2, episodes_per_batch=2, gamma=0.5)
    probs = torch.tensor([[0.75, 0.25]], requires_grad=True)
    actions = [torch.tensor([0]), torch.tensor([0]), torch.tensor([1])]
    with (
        patch.object(trainer._network, "forward", return_value=probs),
        patch.object(Categorical, "sample", side_effect=actions),
    ):
        result = trainer.train(final_eval=False)

    # Returns [1, 2] and [3] have pooled weights [-1, 0] and [1].
    first, second = result.episodes
    assert first.loss == pytest.approx(math.log(0.75))
    assert second.loss == pytest.approx(-math.log(0.25))
    # The optimiser receives the mean of the two episode losses.
    assert probs.grad is not None
    torch.testing.assert_close(probs.grad, torch.tensor([[0.5 / 0.75, -0.5 / 0.25]]))


@pytest.mark.usefixtures("fixed_rng")
def test_updates_on_full_and_final_partial_batches_excluding_evaluation() -> None:
    env = ScriptedEnv((1.0,), (100.0,), (3.0,), (100.0,), (2.0,), (100.0,), (100.0,))
    trainer = env.trainer(count=3, episodes_per_batch=2)
    updates: list[int] = []
    original_step = trainer._optimizer.step

    def record_update() -> None:
        updates.append(env.episode_idx)
        original_step()

    with patch.object(trainer._optimizer, "step", side_effect=record_update):
        result = trainer.train(eval_interval=1, eval_episodes=1)

    assert updates == [2, 4]
    assert [episode.episode for episode in result.episodes] == [0, 1, 2]
    assert [episode.total_reward for episode in result.episodes] == [1, 3, 2]
    assert [evaluation.mean_reward for evaluation in result.evaluations] == [100] * 4
    first, second, final = result.episodes
    assert first.loss is not None and first.loss < 0
    assert second.loss is not None and second.loss > 0
    assert final.loss is not None and final.loss > 0
