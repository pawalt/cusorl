# Local Training Runtime

## What is implemented now

The local runtime is a fully testable subset of the target system.

- `RolloutBackend` generates prompt/action samples.
- `RewardFunction` scores each action into scalar reward.
- `SimplePolicyLearner` updates a lightweight local policy model.
- `AdapterRegistry` and `ModalArtifactStore` version, persist, and list adapter artifacts.
- `ExperimentRunner` executes the full loop: rollout -> reward -> train -> write candidate -> promote.
- Runtime touches are only through a protocol boundary (`ExecutionRuntime`) so every part can be unit-tested locally.
- `RunSpec.resume` + persisted `RunCheckpoint` state allow deterministic resume from the last completed iteration.

This gives a real training loop with working parameter updates while keeping the Modal integration intentionally small.

## Execution graph

```text
Prompt source
  -> RolloutBackend -> RolloutChoice
    -> RewardFunction -> RolloutEpisode
      -> SimplePolicyLearner -> weights state
        -> Adapter manifest + weights -> Registry + Artifact store
          -> optional Modal refresh callback
```

## Component responsibilities

### `cusorl.learning`
- Defines trajectory records (`RolloutChoice`, `RolloutEpisode`).
- Implements `SimplePolicyLearner` with algorithm-aware training steps.
- Exposes deterministic local behavior for tests.

### `cusorl.rewards`
- Keeps reward contracts abstract via `RewardFunction`.
- Includes concrete keyword and weighted reward examples for easy extension.

### `cusorl.storage`
- Uses local filesystem with the same path conventions as the Modal layout.
- Persists manifests, weight payloads, and run checkpoints in a deterministic structure.
- Isolates artifact lifecycle from source-control concerns.

### `cusorl.monarch`
- Owns orchestration types (`RunSpec`, `RunResult`) and lifecycle transitions.
- Coordinates run loops and adapter promotion policies in `ExperimentRunner`.
- Keeps execution-plane calls behind interfaces, not embedded in business logic.
- `RunCheckpoint` is written per iteration for deterministic resume behavior.

### `cusorl.platform`
- `ExecutionRuntime` protocol for deployment hooks such as:
  - refreshing the active adapter in serving
  - publishing run metrics
- Default implementation is no-op.

## Training and rollout algorithms

`RunSpec.algorithm` currently supports:

- `basic`: REINFORCE-style global baseline update.
- `grpo`: group-normalized rewards within a rollout group.
- `gspo`: group-normalized rewards with a clipped update and KL-style penalty term.

This is intentionally a prototype of algorithm shape, not a scientific replacement for production GRPO/GSPO implementations.

The CLI supports each algorithm directly:

```bash
uv run python -m cusorl.demo --algorithm grpo --iterations 6 --batch-size 4
uv run python -m cusorl.demo --algorithm gspo --iterations 6 --batch-size 4
```

The goal is to have an API and test surface that can later swap in a full Megatron learner backend while preserving control-plane contracts.

## How this maps to the target product

### LoRA
- `RunSpec` carries rank/alpha/dropout + target modules.
- Adapter manifests persist LoRA hyper-parameters and family-compatible base checkpoint hash.
- Promotion writes candidate versions as manifests plus serialized learner state.

### Multi-tenant future
- Namespaces are tenant/project/base-model scoped in all paths.
- Registry lookup and listing are already scoped.
- Promotion transitions are explicit states (`candidate` -> `active`).
- Metrics are run/project/tenant scoped logs for observability.

## Where Modal belongs in this stage

At this stage Modal is the eventual transport for:

- loading a chosen manifest into serving containers,
- running Megatron-backed learners,
- publishing artifacts to shared volume-backed storage.

It is intentionally not used for core logic:

- policies and learners are pure Python for deterministic local tests,
- reward and rollout logic is pluggable and can be swapped by implementation.

## Useful commands

```bash
uv sync
uv run pytest
uv run ruff check .
uv run python -m cusorl.demo --iterations 5 --batch-size 4
```
