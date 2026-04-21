# Deployment Host Model

You are right that Modal should not own the framework logic.  
The goal is one importable Python core (`cusorl`) and an execution host that already knows how to run an imported Python function.

Treat the execution host like `torchrun` or Ray:

- the host imports `cusorl`,
- constructs a `RunSpec` (or `TrainingOptions`),
- calls `run_training(...)`,
- and exits with run artifacts in shared storage.

There is no separate in-repo deployment adapter layer required for phase 1.

## What stays in core (`cusorl`)

- `RunSpec`, `RunResult`, checkpoint and manifest models.
- `ExperimentRunner`, registry, learner/rollout/reward contracts.
- Model training and algorithm steps (`basic`, `grpo`, `gspo`).
- Local programmatic invocation (`run_training(...)` and `build_*` helpers).
- Unit tests for training semantics.

These pieces must continue to run with:

- no `modal` imports,
- no hidden host assumptions,
- no knowledge of Modal volumes or functions.

## Execution entrypoint model

### Minimal host function pattern

1. Receive run intent in the function payload or environment:
   - inline JSON `RunSpec`, or
   - simple scalar inputs (`tenant_id`, `project_id`, model config, etc.).
2. Reconstruct `TrainingOptions` or `RunSpec`.
3. Optionally inject runtime hooks (`ExecutionRuntime`) for serving refresh and metrics.
4. Call `run_training(...)` directly.
5. Return/emit final `RunResult` and publish artifacts to the mounted workspace.

The only execution-host-specific code you need is the function wrapper in the
outer deployment package (your existing Modal function module).

## Runtime extension points for Megatron + SGLang

For the first production slice:

- keep a single Modal function that runs `run_training(...)` while you still validate the full loop.

After that is stable:

- keep `run_training(...)` as the contract and move orchestration from one function to multiple functions:
  - one function for Megatron learner step(s),
  - one function for SGLang rollout,
  - one shared checkpoint/manifest namespace on the mounted workspace.

## Migration to multitenancy

The core registry already tracks `tenant_id`, `project_id`, and base family, so the host layer only needs to route runs to base-model shards. No tenant branching belongs in core learner logic.

- no per-tenant branching in learner logic,
- no per-tenant branching in rollout policy code,
- queueing and scheduling can live in future scheduler components outside the adapter.

## Milestones

1. **Phase 1:** run `run_training(...)` from inside a single Modal function (no external adapter code).
2. **Phase 2:** split rollout and learner into separate functions using the same `RunSpec` contract.
3. **Phase 3:** add async orchestration between those functions in your outer orchestration layer.

Completion criteria:

- core runs unchanged with `python -m cusorl.demo` and `run_training(...)`.
- no `cusorl` imports for Modal runtime internals at core import time.
- host-side launch code can be switched between local and Modal by changing only callsite configuration.

## Why this model matches your assumption

The core remains the “what to execute” layer and is fully reusable.
The external Modal function is the “how to execute” layer and can be replaced with another runner (`torchrun`, Ray, Kubernetes job) without changing core RL logic.
That keeps most logic unit-testable and gives you a clean, replaceable boundary when the production topology changes.
