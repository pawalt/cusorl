# Runtime Contracts And Boundaries

This codebase is now split into two layers:

- **Monarch layer (`monarch/`)**: orchestration, lifecycle, resume logic, and deterministic policy updates.
- **Runtime layer (`platform/`, `storage/`, `serving/`)**: environment-specific behaviors (SGLang serving, Modal notifications, file-backed artifacts).

The boundary rule is simple: Monarch code never depends on a concrete server stack.

## Core interfaces

- `Monarch` calls rollout via `RolloutBackend` (`serving/rollout.py`).
- `Monarch` calls serving mutation via `ExecutionRuntime` (`platform/runtime.py`).
- `Monarch` persists and discovers state via `ModalArtifactStore` (`storage/artifacts.py`).
- `Monarch` enforces lifecycle with `AdapterRegistry` (`monarch/registry.py`).

## Minimal modal layer

`platform/runtime.py` stays intentionally small:

1. `refresh_adapter` is a callback when a candidate version is promoted.
2. `publish_metrics` is a callback for observability.

Because both are protocol methods, local execution tests use a recording stub and production uses a real Modal-backed implementation when available.

## Checkpoint contract

`RunCheckpoint` captures resumability in artifact storage:

- `run_id`, tenant scope, base model scope
- adapter hash and LoRA hyperparameters
- `next_iteration`, `iterations_completed`, and best observed reward
- active adapter version for that point in time

Monarch writes this checkpoint after each completed iteration.

Resume invariants are strict on resume:

- `base_model_family` must match
- `base_checkpoint_hash` must match
- `LoRA` rank, alpha, dropout must match
- run seed and algorithm must match
- the referenced adapter must still be `active` in the registry

If any invariant diverges, run resumption fails fast with a clear error.

This gives deterministic local replay semantics without tying orchestration logic to any remote service state.

## Promotion path

On each iteration:

1. rollout produces episodes
2. learner updates local adapter state
3. candidate manifest is written and registered
4. if promotion threshold passes:
   - current active adapter transitions to `archived`
   - candidate transitions to `active`
   - runtime refresh callback is triggered
5. checkpoint and metric stream are persisted

This is the smallest stable path that still supports:

- unit testing of contracts
- restartability
- future swap-in of a real Megatron/SGLang stack
