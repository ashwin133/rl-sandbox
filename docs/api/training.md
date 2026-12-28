# Training

Training APIs provide the extension boundary for implementing and evaluating reinforcement learning algorithms. `BaseTrainer` defines the common lifecycle; the remaining modules contain the current REINFORCE implementation and its checkpoint format.

## Trainer interface

::: rl_sandbox.training.base

## REINFORCE

### Training batches

```python
config = TrainingConfig(num_episodes=500, episodes_per_batch=10)
trainer = ReinforceTrainer(env, config, spec)
result = trainer.train()
```

This run makes 50 policy updates. The default is one episode per update. A batch holds all sampled log probabilities and their computation graphs until the update, so larger batches use more memory.

1. Collect complete episodes with the same policy. Restart discounting at each episode boundary.
2. Compute the mean and sample standard deviation across all decision returns in the batch. Each decision has equal weight. A single return keeps its raw value.
3. Sum the weighted negative log probabilities within each episode. Each episode reports its own loss. Backpropagate the mean of those losses once, including for a smaller final batch.

For example, returns `[1, 2]` and `[3]` have a shared mean of 2 and sample standard deviation of 1. The resulting weights are `[-1, 0]` and `[1]`.

Evaluation never contributes returns or triggers an update. Mid-batch evaluation sees the previous policy. At a batch boundary the update runs first, including before final evaluation.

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

### Decision callback

Pass a callable to inspect the action selected for each observation during one call to `train()`.

```python
from rl_sandbox.models.training import PolicyDecision


def inspect_decision(decision: PolicyDecision) -> None:
    probability = decision.probs[decision.action]
    print(f"Action {decision.action} had probability {probability:.1%}")


result = trainer.train(on_decision=inspect_decision)
```

The callback runs synchronously after action selection and before `env.step()`. It receives the original policy distribution for sampled training actions and greedy periodic and final evaluations. A greedy action can have a probability below 100%. Use the reset context above to identify the episode in a wrapper.

- `observation` keeps the input shape. `probs` is a one-dimensional NumPy array indexed by action ID. Both are independent copies that you can retain or modify.
- `action` is the integer sent to the environment. The reward and next observation become available after the step.
- Exceptions stop the run before that action reaches the environment. Keep callbacks short and avoid changing global random state.
- Omit `on_decision` to avoid snapshot construction and copies. When enabled, each decision uses the same forward pass as the policy.

::: rl_sandbox.training.reinforce

## Episode data

Each step pairs the sampled action with its reward. The policy keeps the log probability connected to the network so that `loss.backward()` can update it. The trainer discards the trajectory after each episode.

::: rl_sandbox.training.trajectory

## Networks

::: rl_sandbox.training.networks

## Checkpoints

::: rl_sandbox.training.checkpoint
