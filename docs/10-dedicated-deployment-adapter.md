# Dedicated Deployment Adapter

You are right that Modal should not own the framework logic.  
The goal is one importable Python core (`cusorl`) and one very thin Modal adapter that only launches and wires runtime resources.

## What the adapter is

The dedicated adapter is a deployment layer that:

1. Builds a concrete run execution plan from importable `RunSpec` objects.
2. Creates the Modal image, secrets, volumes, and cluster topology needed for that run.
3. Invokes one or more Modal entrypoints and returns a handle.
4. Translates adapter-level status into control-plane-friendly state.

The adapter does not contain orchestration algorithms.

## What stays in core (`cusorl`)

- `RunSpec`, `RunResult`, checkpoint and manifest models.
- `ExperimentRunner`, registry, learner/rollout/reward contracts.
- Model training and algorithm steps (`basic`, `grpo`, `gspo`).
- Local programmatic invocation (`run_training(...)` and `build_*` helpers).
- Unit tests for training semantics.

These pieces must continue to run with:

- no `modal` import,
- no cluster credentials,
- no knowledge of Modal volumes or functions.

## Proposed package shape

- Keep core modules unchanged: `src/cusorl/...`.
- Add an adapter namespace:

```text
src/cusorl/adapters/
  __init__.py
  protocol.py
  local.py
  modal.py
```

`protocol.py` defines a tiny interface:

- `DeploymentAdapter`
  - `submit(run_spec, *, components, workspace_root, config) -> RunHandle`
  - `status(handle) -> RunStatus`
  - `cancel(handle) -> None`
- `RunHandle`
  - `adapter_run_id`
  - `status`
  - `artifact_root`
  - optional `result` for sync mode

`local.py` implements the same interface with direct in-process execution by calling existing `run_training(...)`.

`modal.py` is optional and only imported when explicitly requested.

## How the Modal adapter should be minimal

1. Receive an already-built `RunSpec` (or a serialized equivalent) from caller code.
2. Serialize run intent and dependencies into the shared run workspace.
3. Build an image from the repo lockfile via `uv` (once per adapter/container version).
4. Launch one Modal entrypoint function:
   - imports `cusorl` from the same code package,
   - reconstructs `RunSpec`,
   - calls existing `run_training(...)`.
5. Persist return status and logs back to the artifact root.
6. Expose lightweight polling methods from the local API.

No learner math, no reward math, no registry mutation logic, no metric-shape logic is implemented in the adapter.

## Data movement model

- The adapter passes only IDs and paths through Modal.
- Core logic always uses `ModalArtifactStore` paths written in the shared workspace.
- `ModalAdapter` maps:
  - `run_id`, `tenant_id`, `project_id`, `base_model_family`
  to the canonical path layout,
  and reads/writes the same manifest and checkpoint files as local runs.
- `ModalRuntime.refresh_adapter` and `publish_metrics` remain callback-style hooks so the control-plane can still be tested without a real cluster.

## Modal-aware extension points for Megatron + SGLang

For the first production slice:

- launch a single remote function that runs current local training loop for end-to-end validation.

After that is stable:

- replace the remote function target with a cluster launch pattern from `multinode-training-guide`:
  - `run_learners` entrypoint: Megatron training job.
  - `run_rollout` entrypoint: SGLang generation service.
  - shared volume for checkpoints and manifests.

The adapter boundary does not change; only runtime composition does.

## Migration to multitenancy

The core registry already tracks `tenant_id`, `project_id`, and base family, so the adapter only needs to route runs to the requested base model shard:

- no per-tenant branching in learner logic,
- no per-tenant branching in rollout policy code,
- queueing and scheduling can live in future scheduler components outside the adapter.

## Milestones

1. `protocol`: adapter interface + handle/status dataclasses, local backend.
2. `modal minimal`: one-Function Modal launch path that runs `run_training(...)` from a serialized `RunSpec`.
3. `modal split-plane`: replace one-function path with separate learner and rollout plane entrypoints.

Completion criteria:

- core runs unchanged with `python -m cusorl.demo` and `run_training(...)`.
- `from cusorl.adapters.modal import run_on_modal` works without changing learner semantics.
- no Modal imports at import time in core package.
- Modal path can be switched on/off with one module import.

## Why this model matches your assumption

The adapter is deployed, but not authoritative. It is the “how to execute” layer, while `cusorl` remains the “what to execute” layer.
That keeps most logic unit-testable and gives you a clean, replaceable boundary when the production topology changes.
