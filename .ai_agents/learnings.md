# Learnings — .ai_agents/learnings.md

## Repository positioning

- Issue: Active project documentation described the repository as a CartPole or REINFORCE demo.
- What misunderstanding happened: Concrete first implementations were presented as the repository's identity instead of examples built on shared extension points.
- Why it was wrong: The intended product is a toolbox for evaluating new reinforcement learning algorithms across registered environments. CartPole, Acrobot, and REINFORCE describe current coverage, not the architectural boundary.
- What to do next time: Frame trainers and environments as implementations of the toolbox contracts, and audit README, CLI, package metadata, generated docs, and agent context whenever project positioning changes.

## Scripted training tests

- Issue: ScriptedEnv.step required the reader to reconstruct episode state from list lengths and mutation order.
- What misunderstanding happened: I treated the action log as both a record and a clock.
- Why it was wrong: Appending an action changed which reward the next expression selected. The return tuple also hid how the two end flags differed.
- What to do next time: Give episode and step indices explicit names, keep transitions visible and separate the expected training and evaluation data in tests.

## Policy variable names

- Issue: I expanded `dist` and `probs` in the readability pass.
- What misunderstanding happened: I assumed expanding every abbreviation improved clarity.
- Why it was wrong: These names are familiar in PyTorch code and consistent with nearby tests.
- What to do next time: Keep `dist` for a distribution and `probs` for action probabilities.
