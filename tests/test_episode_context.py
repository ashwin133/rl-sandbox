"""A recorder must be able to identify episodes from reset options alone."""

from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from rl_sandbox.envs.registry import SUPPORTED_ENVS
from rl_sandbox.models.training import EpisodeContext, TrainingConfig
from rl_sandbox.training.reinforce import ReinforceTrainer
from tests.conftest import ScriptedEnv

pytestmark = pytest.mark.usefixtures("fixed_rng")


def test_default_schedule_distinguishes_both_batches_at_episode_100() -> None:
    env = ScriptedEnv(*[(1.0,)] * 115)
    result = env.trainer(count=100).train()

    contexts = [options["episode_context"] for options in env.reset_options]
    assert len(contexts) == 115
    assert len(set(contexts)) == 115
    first_half = [EpisodeContext("training", i) for i in range(50)]
    second_half = [EpisodeContext("training", i) for i in range(50, 100)]
    after_50 = [EpisodeContext("evaluation", 49, i) for i in range(5)]
    after_100 = [EpisodeContext("evaluation", 99, i) for i in range(5)]
    final = [EpisodeContext("evaluation", 99, i, is_final=True) for i in range(5)]
    assert contexts == first_half + after_50 + second_half + after_100 + final
    assert len(result.episodes) == 100
    assert [batch.episode for batch in result.evaluations] == [49, 99, 99]
    assert [batch.is_final for batch in result.evaluations] == [False, False, True]


def test_custom_schedule_keeps_evaluation_rewards_out_of_training() -> None:
    training = [(1.0,), (2.0,)]
    periodic = [(10.0,), (20.0,)]
    final = [(30.0,), (40.0,)]
    env = ScriptedEnv(*training, *periodic, (3.0,), *final)
    result = env.trainer(count=3).train(eval_interval=2, eval_episodes=2)
    assert [options["episode_context"] for options in env.reset_options] == [
        EpisodeContext("training", 0),
        EpisodeContext("training", 1),
        EpisodeContext("evaluation", 1, 0),
        EpisodeContext("evaluation", 1, 1),
        EpisodeContext("training", 2),
        EpisodeContext("evaluation", 2, 0, is_final=True),
        EpisodeContext("evaluation", 2, 1, is_final=True),
    ]
    assert result.final_avg_reward == 2.0
    assert [batch.n_episodes for batch in result.evaluations] == [2, 2]
    assert [batch.mean_reward for batch in result.evaluations] == [15, 35]


@pytest.mark.parametrize(
    "interval, final_eval, expected",
    [
        (None, True, [EpisodeContext("evaluation", 0, 0, is_final=True)]),
        (1, False, [EpisodeContext("evaluation", 0, 0)]),
        (None, False, []),
    ],
    ids=["final-only", "periodic-only", "no-evaluation"],
)
def test_independent_evaluation_switches(
    interval: int | None, final_eval: bool, expected: list[EpisodeContext]
) -> None:
    env = ScriptedEnv((1.0,), (2.0,))
    result = env.trainer().train(
        eval_interval=interval, eval_episodes=1, final_eval=final_eval
    )
    contexts = [options["episode_context"] for options in env.reset_options]
    assert contexts == [EpisodeContext("training", 0), *expected]
    assert len(result.evaluations) == len(expected)


@pytest.mark.parametrize("name", ["eval_interval", "eval_episodes"])
@pytest.mark.parametrize("value", [0, -1, False, 1.5])
def test_invalid_schedule_fails_before_reset(name: str, value: Any) -> None:
    env = ScriptedEnv((1.0,))
    with pytest.raises(ValueError, match=name):
        env.trainer().train(**{name: value})
    assert env.action_history == []


def test_empty_run_has_no_valid_index_for_final_evaluation() -> None:
    env = ScriptedEnv((1.0,))
    with pytest.raises(ValueError, match="num_episodes"):
        env.trainer(count=0).train()
    assert env.action_history == []


def test_trainer_owns_context_without_overwriting_caller_options() -> None:
    env = ScriptedEnv((1.0,), (1.0,), (1.0,))
    options = {"episode_context": "stale", "scenario": "test"}
    env.trainer().train(eval_interval=1, eval_episodes=1, reset_options=options)
    assert options == {"episode_context": "stale", "scenario": "test"}
    for reset in env.reset_options:
        assert isinstance(reset["episode_context"], EpisodeContext)
        assert reset["scenario"] == "test"
    assert env.reset_options[0] is not env.reset_options[1]
    assert env.reset_options[1] is not env.reset_options[2]


class RecordingWrapper(gym.Wrapper):
    """Observe options before forwarding them to a real Gymnasium environment."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.contexts: list[EpisodeContext] = []

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        assert options is not None
        self.contexts.append(options["episode_context"])
        observation, info = self.env.reset(seed=seed, options=options)
        # CartPole uses low and high to sample the initial observation.
        np.testing.assert_array_equal(observation, np.zeros(4))
        return observation, info


def test_wrapper_and_cartpole_receive_fresh_options_each_reset() -> None:
    options = {"low": 0.0, "high": 0.0}
    with RecordingWrapper(gym.make("CartPole-v1", max_episode_steps=2)) as env:
        trainer = ReinforceTrainer(
            env, TrainingConfig(num_episodes=1), SUPPORTED_ENVS["CartPole-v1"]
        )
        trainer.train(eval_interval=None, eval_episodes=1, reset_options=options)
        assert env.contexts == [
            EpisodeContext("training", 0),
            EpisodeContext("evaluation", 0, 0, is_final=True),
        ]
    assert options == {"low": 0.0, "high": 0.0}
