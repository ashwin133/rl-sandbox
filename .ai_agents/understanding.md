# Architecture — .ai_agents/understanding.md

## Overview

`rl-sandbox` is a toolbox for implementing, training, evaluating, and comparing reinforcement learning algorithms on Gymnasium environments. The Python distribution is named `rl-sandbox` and exposes the `rl_sandbox` import package. It separates algorithm-specific trainers and policies from reusable environment execution, metrics, checkpoints, replay, persistence, and visualisation infrastructure.

REINFORCE is the first complete algorithm implementation. `CartPole-v1` and `Acrobot-v1` are the initial registered discrete-action environments used to exercise the toolbox; neither defines the repository's intended scope.

## Extension Boundaries

- **Training algorithms** implement `BaseTrainer` and return the shared `TrainingResult` contract. Algorithm-specific code belongs under `rl_sandbox/training/`.
- **Runtime policies** implement `BaseActionPolicy`, allowing `EpisodeRunner` and the viewer to execute an algorithm without depending on its trainer.
- **Checkpoints** include an `algorithm` discriminator, environment id, network dimensions, and weights. Each algorithm loader validates compatibility before constructing a policy.
- **Environments** are declared through `EnvSpec` in `SUPPORTED_ENVS` and wrapped by `GymEnvApp`. Current support assumes a vector `Box` observation space and discrete actions.
- **Evaluation data** uses shared Pydantic models for episode metrics, deterministic evaluation results, training results, recordings, and replay data.

## Async Architecture

Live simulation uses two concurrent tasks coordinated by an `asyncio.Lock`:

1. **Simulation task** (`EpisodeRunner.run_episode`) steps the environment through a `BaseActionPolicy`, then handles termination and reset.
2. **Viewing task** (`EnvViewer.render_live`) snapshots environment frames under the same lock and displays them with matplotlib.

Both tasks share the `gym.Env` owned by `GymEnvApp`. The lock limits mutual exclusion to `env.step()`, `env.reset()`, and `env.render()` calls. Short sleeps after releasing the lock yield control to the event loop. Matplotlib integrates with asyncio through a non-blocking window and a manual event-loop pump.

## Module Structure

```text
rl_sandbox/
├── __main__.py          # CLI dispatcher
├── cli/
│   ├── run_sim.py       # Live simulation for a selected env and policy
│   ├── train.py         # Current REINFORCE training command
│   └── playback.py      # Recorded-frame playback command
├── envs/
│   ├── base.py          # BaseEnvApp environment-wrapper contract
│   ├── gym_env.py       # Generic GymEnvApp implementation
│   └── registry.py      # EnvSpec and SUPPORTED_ENVS
├── models/
│   ├── episode.py       # Step and episode contracts
│   ├── batch.py         # Batch execution contracts
│   ├── recording.py     # On-disk recording metadata
│   ├── replay.py        # In-memory replay data
│   └── training.py      # Training and evaluation metrics
├── policy/
│   ├── base.py          # BaseActionPolicy contract
│   ├── random.py        # Random baseline policy
│   └── reinforce.py     # Training, simulation and greedy action selection
├── training/
│   ├── base.py          # BaseTrainer algorithm contract
│   ├── reinforce.py     # REINFORCE trainer and evaluation loop
│   ├── trajectory.py    # Decisions and rewards for one update
│   ├── networks.py      # Current policy network
│   └── checkpoint.py    # Checkpoint schema, storage and validation
├── episode.py           # Async episode and batch execution
├── file_ops.py          # Recording persistence
├── replay.py            # Environment-independent frame replay
├── viewer.py            # Live visualisation orchestration
├── render.py            # Frame animation and display
├── plot.py              # Static frame plotting
├── utilities.py         # Output-directory utilities
└── logging_config.py    # Logging configuration
```

## Key Components

- **`BaseTrainer` / `ReinforceTrainer`** — common training lifecycle and the first algorithm implementation. REINFORCE collects full trajectories, calculates discounted normalised returns, updates policy weights, records entropy, and runs deterministic evaluations.
- **`BaseActionPolicy` / policies** — environment-facing action selection. `RandomActionPolicy` is a baseline; `ReinforcePolicy` shares the trainer’s network. The policy samples from a categorical distribution (`dist`) built from action probabilities (`probs`). Only training keeps gradients. Each ReinforceTrajectory pairs decisions with rewards until the episode update.
- **`BaseEnvApp` / `GymEnvApp`** — environment ownership and concurrency boundary, parameterised by `EnvSpec` rather than a specific task.
- **`EpisodeRunner`** — algorithm-agnostic episode and batch execution with optional frame capture.
- **`EnvSpec` / `SUPPORTED_ENVS`** — environment metadata for timing, reward thresholds, rolling evaluation windows, and episode caps.
- **`Checkpoint`** — self-describing model payload with an open-ended algorithm name so new algorithms can add loaders without changing the schema.
- **`ReplayRunner` / `FileOps`** — recording persistence and replay independent of a live environment.
- **`EnvViewer` / `MatplotlibAnimator`** — live display using injected environment and renderer dependencies.

## Documentation

MkDocs and mkdocstrings generate the public API site from source signatures and docstrings. `mkdocs.yml` defines the navigation, `docs/` holds the landing and API pages, and `.github/workflows/docs.yml` publishes strict builds to the `gh-pages` branch after pushes to `main`. GitHub Pages serves that branch at `https://ashwin133.github.io/rl-sandbox/` with HTTPS enforced.

## Releases

Version 0.5.0 adds the optional REINFORCE on_decision callback for sampled training and greedy evaluation. Checkpoints remain compatible.

Version 0.4.0 adds configurable evaluation and EpisodeContext at reset. The default evaluation schedule and checkpoint format are unchanged.

Version 0.3.0 includes the REINFORCE trainer and policy refactor from PRs #9–11. The public trainer API and checkpoint format remain compatible with 0.2.1.

`.github/workflows/release.yml` runs when a `v*` tag is pushed. It validates the tagged commit, builds the wheel and source archive from `pyproject.toml`, and attaches only `dist/*.whl` and `dist/*.tar.gz` to a GitHub Release. Release tags must correspond to the project version and must be created from the merged `main` commit.

## Validation

Run the checks in this order:

```bash
uv run ruff format --check .
uv run ruff check .
uv run pyrefly check
uv run pytest -v
uv run mkdocs build --strict
```

Tests use pytest, mock matplotlib at `rl_sandbox.render`, and run async components with `asyncio.run()` plus explicit task cancellation where needed.

REINFORCE regression tests use `ScriptedEnv` in `tests/conftest.py` to replay fixed rewards. Each reset selects the next episode and resets the step index. The step index selects the next reward and the action history records what the policy chose. The learning tests check known losses and the direction of real Adam updates. Evaluation tests check greedy decisions, frozen parameters and mode restoration. The CartPole integration test compares predictions after checkpoint loading.

Hatchling applies the root `.gitignore` during builds. Keep `/models/` anchored so checkpoints stay out of distributions and `rl_sandbox/models/` ships. CI runs `uv run poe test-wheel` to test the installed wheel outside the checkout. CI sets `WHEEL_DIST` to keep both archives in the runner's temporary directory for a separate checkpoint exclusion check.
The outer Poe sequence cleans up the temporary test directory and propagates failures from the inner build and test sequence.

## Episode identity during training

ReinforceTrainer.train owns periodic and final evaluation scheduling. Each Gymnasium reset includes a frozen EpisodeContext in options["episode_context"]. Training indices are zero-based. Evaluation games reuse the preceding training index and count from zero within each batch. EvalResult.is_final distinguishes the final batch when the last training episode also triggers periodic evaluation. Recorders can select episodes from these labels without counting resets.

## Decision observation

ReinforceTrainer.train forwards its optional on_decision callback to sampled and greedy policy selection for one run. ReinforcePolicy copies the input and detached probabilities into a PolicyDecision only when requested. The callback runs before the environment step. Learning still uses TrainingDecision and the existing trajectory.

## REINFORCE batches

TrainingConfig.episodes_per_batch defaults to one. ReinforceTrainer.train collects complete trajectories, computes reward-to-go separately per episode and standardises all decision returns together. Each batch gets one Adam step on the mean of the episode losses. A partial batch is flushed at the end. Evaluation observes the latest committed weights without adding transitions or forcing an update.
