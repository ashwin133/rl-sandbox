# Optional REINFORCE decision callback

Expose the original observation, action probabilities and selected action without a private network hook. Keep the existing training loop, optimizer, reset context, results and checkpoint format.

## One implementation stage

1. Add regression and integration coverage in `tests/test_decision_callback.py`.
2. Define `PolicyDecision` and the callback type in `rl_sandbox/models/training.py`. Pass the callback through `training/reinforce.py` into sampled and greedy selection in `policy/reinforce.py`.
3. Only copy data for a registered callback. Notify synchronously after selection and before stepping. Never retain snapshots in the learning trajectory.
4. Update the README, training API guide and agent notes. Check Ruff, Pyrefly, source and wheel tests and strict documentation.

```mermaid
classDiagram
    ReinforceTrainer --> ReinforcePolicy
    ReinforcePolicy --> PolicyDecision : snapshots
    PolicyDecision : observation
    PolicyDecision : probs
    PolicyDecision : action
```

```mermaid
sequenceDiagram
    Trainer->>Policy: Select action with optional callback
    Policy->>Network: Forward once
    Network-->>Policy: Probabilities
    opt Callback supplied
        Policy->>Observer: Decision snapshot
    end
    Policy-->>Trainer: Selected action
    Trainer->>Environment: step(action)
```

## Progress

- [x] Approved approach. Test timing, original probabilities, greedy evaluation, isolation, error propagation and opt-out.
- [x] Implemented and validated with Ruff, Pyrefly, strict docs and 195 tests from source and installed wheel.
