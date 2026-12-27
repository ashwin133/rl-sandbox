# Training

Training APIs provide the extension boundary for implementing and evaluating reinforcement learning algorithms. `BaseTrainer` defines the common lifecycle; the remaining modules contain the current REINFORCE implementation and its checkpoint format.

## Trainer interface

::: rl_sandbox.training.base

## REINFORCE

::: rl_sandbox.training.reinforce

## Episode data

Each step pairs the sampled action with its reward. The policy keeps the log probability connected to the network so that `loss.backward()` can update it. The trainer discards the trajectory after each episode.

::: rl_sandbox.training.trajectory

## Networks

::: rl_sandbox.training.networks

## Checkpoints

::: rl_sandbox.training.checkpoint
