# Task Log — .ai_agents/task.md

## Feature 005a: Async Architecture — DONE

Branch: `feature/004-episode-management`

- [x] Decoupled simulation + viewing into async tasks via `asyncio.TaskGroup`
- [x] DI of env + lock into `CartPoleViewer`
- [x] Episode reset logic in `CartPoleApp` (`loop_policy_over_episodes`, `apply_policy_until_episode_end`)
- [x] Explicit figure/axes ownership in `MatplotlibAnimator` (`_ensure_fig` with `plt.subplots`)
- [x] Fixed duplicate matplotlib figure bug
- [x] Tests updated and passing (55/55)
- [x] Validation pipeline passing (ruff format, ruff check, pyrefly, pytest)
- [x] Plan split into 005a (async) and 005b (episode management) with PlantUML diagrams

## Feature 005b: Episode Management — DONE

- [x] `StepResult`, `EpisodeConfig`, `BatchConfig`, `EpisodeResult`, `BatchResult` models
- [x] `CartPoleApp.apply_action` returns `StepResult`
- [x] `EpisodeRunner` with async `run_episode` (lock-aware, auto-reset, max_steps)
- [x] `run_batch` for sequential multi-episode runs
- [x] Persistence: `log_batch_to_file` (.npz + .json) and `load_batch_from_file`
- [x] Integration: `__main__.py` uses `EpisodeRunner`, old loop methods removed from `CartPoleApp`
- [x] 80/80 tests passing, full validation pipeline green

## Feature 006: Playback from Logs — DONE

- [x] `EpisodeRecording`, `BatchRecording` models for disk persistence metadata
- [x] `EpisodeReplay`, `BatchReplay` dataclasses for in-memory replay objects
- [x] `replay_freq` on `BatchConfig` — controls which episodes get frames captured at sim time
- [x] `run_episode(capture_frames=True)` grabs `env.render()` under same lock as `env.step()`
- [x] `run_batch` selects episodes by `replay_freq` for frame capture
- [x] `FileOps` class — `save` (frames .npz + metadata .json) and `load_batch_replay`
- [x] Old persistence methods removed from `EpisodeRunner`
- [x] `ReplayRunner` — pure frame playback via `init_display()` / `display_frame()` on renderer
- [x] Replay speed read from recording metadata, not CLI
- [x] `init_display()` and `display_frame()` added to `BaseRenderer` / `MatplotlibAnimator`
- [x] CLI: `run-sim --replay-freq N`, `playback-from-logs --path <dir>`
- [x] Old incompatible log files deleted
- [x] 101/101 tests passing, full validation pipeline green

## Feature 007: REINFORCE Training from Scratch — DONE

- [x] `PolicyNetwork` nn.Module (two hidden layers, ReLU, Softmax output)
- [x] `TrainingConfig`, `EpisodeMetrics`, `EvalResult`, `TrainingResult` pydantic models
- [x] `BaseTrainer` ABC
- [x] `ReinforceTrainer` — full REINFORCE (Monte Carlo policy gradient) training loop
- [x] Per-episode policy entropy tracking
- [x] Periodic deterministic (argmax) evaluation passes
- [x] `ReinforcePolicy` as `BaseActionPolicy` subclass
- [x] Save/load via PyTorch state_dict
- [x] CLI: `python -m app train --episodes N --lr X --init-model PATH`
- [x] CLI: `__main__.py` split into per-mode modules under `app/cli/`
- [x] DQN work stashed on side branch `wip/dqn-and-reinforce`
- [x] `learnings/` docs covering loss equation, gradient descent + backprop,
      problems with the REINFORCE loss, and the baseline bias in CartPole
- [x] 126/126 tests passing

## Feature 010: Public API Documentation Site — DONE

Branch: `feature/010-api-docs`
Plan: `feature_plans/010_api_docs_20260504/plan.md`

- [x] Branch checked out, stray empty `rl_sandbox 2` directory removed
- [x] Plan authored — MkDocs + mkdocstrings + GitHub Pages, 4 stages
- [x] Plan approved by operator through implementation request (2026-08-03)
- [x] Stage 1 — docs dependency group, lockfile, `mkdocs.yml`, and site skeleton
- [x] Stage 2 — generated API coverage for every public package module
- [x] Stage 3 — `.github/workflows/docs.yml` strict build and `gh-pages` deploy
- [x] Stage 4 — README, package metadata, CLI copy, and `.ai_agents` updated to position the project as an RL algorithm evaluation toolbox
- [x] Final validation — strict docs build, Ruff formatting/lint, Pyrefly, and 140 tests pass (2026-08-03)
- [x] Follow-up — made the `gh-pages` deployment branch explicit in the workflow (2026-08-03)
- [ ] Post-merge manual: enable GitHub Pages on `gh-pages` branch in repo Settings

## Feature 008: Generic Environment Support — DONE

- [x] `EnvSpec` pydantic model with per-env metadata (id, tau, solved threshold, max steps)
- [x] `SUPPORTED_ENVS` registry — initial entries: CartPole-v1, Acrobot-v1
- [x] `BaseEnvApp` ABC + `GymEnvApp` concrete (replaces `CartPoleApp`)
- [x] `EpisodeRunner` accepts `BaseEnvApp`; physics tick from `app.spec.physics_tick_s`
- [x] `BatchRecording` and `BatchReplay` embed full `EnvSpec` (replay self-describing)
- [x] `ReinforceTrainer` parameterised by `EnvSpec` — solved threshold, rolling window from spec
- [x] `TrainingResult` carries `env_spec` field for analysis
- [x] Self-describing checkpoint format: dict with state_dict, env_id, sizes, hidden_size
- [x] `ReinforcePolicy.load(path, expected_env_id)` rejects mismatched envs
- [x] `--env` required on `train` and `run-sim` CLI commands
- [x] Saved-model filename includes env id (e.g., `cartpole-v1_best.pt`)
- [x] `CartPoleViewer` renamed to `EnvViewer`
- [x] CartPole policy re-trained in new format
- [x] All tests passing including new env-registry, GymEnvApp, and checkpoint-validation tests

## Release 0.2.0 Preparation — DONE

- [x] Incremented the project version from `0.1.0` to `0.2.0` (2026-08-09)
- [x] Aligned the Python distribution and repository references under the `rl-sandbox` name (2026-08-09)
- [x] Documented the tag-driven GitHub Release process
- [x] Regenerated `uv.lock` and built the `0.2.0` wheel and source archive
- [x] Ruff formatting/lint, Pyrefly, and all 140 tests pass (2026-08-09)

## Release 0.2.0 Publication — DONE

- [x] Tagged merged `main` as `v0.2.0` and pushed the tag (2026-08-09)
- [x] Release workflow passed and published the wheel and source archive
- [x] Removed the unintended `default.gitignore` release asset
- [x] Restricted future release uploads to `*.whl` and `*.tar.gz`
- [x] Enabled GitHub Pages from `gh-pages` at `/`; HTTPS site verified at `https://ashwin133.github.io/rl-sandbox/` (2026-08-09)

## Release 0.2.1 Preparation — DONE (2026-12-26 19:58 UTC)

- [x] Reproduced missing model sources in both 0.2.0 archives and scoped checkpoint exclusion to the repository root.
- [x] Added CI archive and isolated import checks. Ruff, Pyrefly, 140 unit tests and the packaging check passed locally.
- [x] Prepared version 0.2.1 for review. Tagging and publication await approval and merge.
- [x] Replaced source inventory and import lists with the existing suite in an isolated wheel environment. All 140 tests passed from the checkout and the installed wheel (2026-12-26 20:08 UTC).
- [x] Added the packaging marker and Poe task, and switched CI to one installed suite run. Local checks passed with 3 marked tests and 143 combined (2026-12-26 20:16 UTC).
- [x] Replaced the Bash runner with shared Poe tasks using isolated uv installs. Packaging-only and full wheel runs passed (2026-12-26 20:23 UTC).
- [x] Verified Poe removes the temporary wheel directory on success and after a deliberate pytest failure while returning status 1 (2026-12-26 20:26 UTC).
- [x] Applied the packaging marker to each test individually for readability (2026-12-26 20:42 UTC).
- [x] Removed packaging-specific tests, marker and command. CI runs the existing 140 tests against the wheel and checks both archives for checkpoints (2026-12-26 20:54 UTC).

## REINFORCE regression tests — DONE (2026-12-27 00:17 UTC)

- [x] Added 28 cases covering episode boundaries, action selection, returns, gradients, evaluation, training results and checkpoint reuse. The full suite passed 168 tests.
- [x] Verified that tests fail for nine isolated changes to the trainer, including disabling Adam, reversing the loss sign, skipping normalisation and updating weights during evaluation. Production code is unchanged.

## REINFORCE training loop — DONE (2026-12-27 00:57 UTC)

- [x] Paired decisions with rewards, moved action selection into the policy and shared checkpoint validation. The trainer still runs the episode, evaluation and optimiser directly.
- [x] Verified exact agreement with 5e88ef1 on three seeded scripted runs of 52 training episodes each. All 171 tests passed from source and the installed wheel. Ruff, Pyrefly and the strict documentation build passed.

## REINFORCE readability — DONE (2026-12-27 18:13 UTC)

- [x] Reviewed PRs #9 and #10, made scripted episode state explicit, clarified test schedules and learning calculations, and added three fixture regression cases.
- [x] All 174 tests passed from source and the installed wheel. Ruff, Pyrefly, strict docs and three seeded comparisons against 6a9ad27 passed.

- [x] Restored `dist` and `probs` in the policy and learning test (2026-12-27 18:20 UTC).

## Release 0.3.0 preparation — DONE (2026-12-27 18:25 UTC)

- [x] Updated the project and lockfile versions for PRs #9–11. Verified both archives, Ruff, Pyrefly and 174 tests from source and the installed wheel.

## Evaluation scheduling and episode identity — DONE (2026-12-27 22:17 UTC)

- [x] Added independent evaluation controls, reset context and final-batch labels. Documented the options and tested reset ordering and passthrough with CartPole.
- [x] Ruff, Pyrefly, strict docs and 190 tests passed from source and the installed wheel. Three seeded runs matched main on actions, existing metrics and final weights.

## Release 0.4.0 preparation — DONE (2026-12-27 23:23 UTC)

- [x] Updated the package and lockfile after PR #12. Verified both archives, Ruff, Pyrefly and 190 tests from source and the installed wheel.

## REINFORCE decision callback — DONE (2026-12-28 14:15 UTC)

- [x] Added optional on_decision for training, periodic and final evaluation. Ruff, Pyrefly, strict docs and 195 tests passed from source and the installed wheel. A local Arena Fighter smoke test matched 32 recorded actions.

## Release 0.5.0 preparation — DONE (2026-12-28 14:23 UTC)

- [x] Updated the version and lockfile after PR #13. Verified both archives, Ruff, Pyrefly and 195 tests from source and the installed wheel.

## Batched REINFORCE returns (2026-12-28 17:35 UTC)

- [x] Pool discounted returns across complete episodes, test update timing and preserve single-episode defaults.
