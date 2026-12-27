# Training

Training APIs provide the extension boundary for implementing and evaluating reinforcement learning algorithms. `BaseTrainer` defines the common lifecycle; the remaining modules contain the current REINFORCE implementation and its checkpoint format.

## Trainer interface

::: rl_sandbox.training.base

## REINFORCE

### Evaluation schedule

```python
result = trainer.train(eval_interval=50, eval_episodes=5, final_eval=True)
```

These defaults run five greedy games every 50 completed training episodes and five more at the end. A 100-episode run makes 115 environment resets. Only the 100 training episodes update the network or contribute to the rolling reward.

Set `eval_interval=None` to skip periodic batches and `final_eval=False` to skip the final batch. Use both to train without evaluation. The interval (when enabled) and batch size must be positive integers.

### Episode identity

Gymnasium wrappers can read `options["episode_context"]` in `reset()` before forwarding the options to the environment. The frozen `EpisodeContext` comes from `rl_sandbox.models.training`. All indices start at zero. For the end of the example run, the wrapper sees the following contexts in order.

| Mode | episode_idx | evaluation_idx | is_final |
| --- | ---: | --- | --- |
| training | 99 | None | False |
| evaluation | 99 | 0 through 4 | False |
| evaluation | 99 | 0 through 4 | True |

Match each evaluation batch to its `EvalResult` using `episode` and `is_final`. The trainer passes a fresh shallow copy of `train(reset_options=...)` to each reset and replaces only the reserved `episode_context` entry. Environments should accept Gymnasium's `options` keyword and ignore metadata they do not use.

::: rl_sandbox.training.reinforce

## Episode data

Each step pairs the sampled action with its reward. The policy keeps the log probability connected to the network so that `loss.backward()` can update it. The trainer discards the trajectory after each episode.

::: rl_sandbox.training.trajectory

## Networks

::: rl_sandbox.training.networks

## Checkpoints

::: rl_sandbox.training.checkpoint
