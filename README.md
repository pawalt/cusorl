# cusorl

`cusorl` is the initial scaffold for a Modal-native reinforcement learning framework with:

- Monarch as the orchestrator
- Megatron-LM as the learner backend
- SGLang as the inference server
- Modal volumes as the backing store for large training artifacts

## Repository workflow

- Use `jj` for local version control.
- Use Git/GitHub as the remote and CI surface.
- Use `uv` for Python environments, locking, and command execution.

## Quick start

```bash
uv sync
uv run pytest
```

If you need Modal access in this environment:

```bash
source ~/.codex/modal.env
export MODAL_ENVIRONMENT=peyton-agents
```

## Layout

- [docs/README.md](./docs/README.md): architecture and planning docs
- `src/cusorl/`: Python package
- `tests/`: unit tests
- `.github/workflows/ci.yml`: CI entrypoint

## Current scope

This scaffold intentionally focuses on:

- versioned schemas
- Modal volume path conventions
- a testable Python package layout
- CI and local developer workflow
- algorithm-specific local learner updates (`basic`, `grpo`, `gspo`) through a deterministic core

Recent updates now include a testable local RL runtime:

- rollout generation abstraction
- reward plugin contracts
- adapter manifest registry with lifecycle transitions
- a local policy learner that trains and emits adapter artifacts
- end-to-end experiment runner
- local promotion policy with active/archived transitions
- execution-plane boundary for Modal with a no-op default runtime

You can also run explicit algorithm modes from code via `RunSpec.algorithm` (`basic`, `grpo`, `gspo`).

## Programmatic API

Use the package API directly from Python without the CLI:

```python
from cusorl import run_training, TrainingOptions

result = run_training(
    options=TrainingOptions(
        tenant_id="tenant-1",
        project_id="project-a",
        base_model_family="qwen2.5-0.5b",
        base_checkpoint_hash="sha256:qwen2.5-0.5b",
        run_id="api-demo",
        max_iterations=2,
        episodes_per_iteration=2,
        algorithm="grpo",
        backend="hf",
        hf_model_id="Qwen/Qwen2.5-0.5B",
        hf_device="cpu",
    )
)

print(result.run_id, result.active_adapter_version)
```

You can also run with explicit injected runtime components:

```python
result = run_training(
    run_spec=run_spec,
    learner=my_learner,
    rollout_backend_impl=my_rollout_backend,
    reward_function=my_reward_fn,
    artifact_store=my_store,
)
```

## Real HF + LoRA training smoke path

For a real model-backed smoke run:

```bash
uv sync --group ml
uv run python -m cusorl.demo \
  --backend hf \
  --hf-model-id Qwen/Qwen2.5-0.5B \
  --rollout-backend local \
  --iterations 2 \
  --batch-size 3 \
  --algorithm grpo
```

You can swap `Qwen/Qwen2.5-0.5B` with other HF checkpoints (for example 0.6B-class models).
If you do, reduce batch size and sequence length first.

Run a local demo:

```bash
uv run python -m cusorl.demo --iterations 3 --batch-size 2 --algorithm grpo
```

To resume a run, rerun with the same `--run-id`:

```bash
uv run python -m cusorl.demo --iterations 10 --batch-size 3 --run-id local-demo --resume
```

To force a fresh training pass with a matching run id, disable resume:

```bash
uv run python -m cusorl.demo --iterations 3 --batch-size 2 --run-id local-demo --no-resume
```

`--no-resume` still seeds from the current active lineage for that base model family, so if that lineage is already used by another run id, use a new `--run-id` to avoid adapter version collisions.

That command runs the first real training cycle end-to-end and writes run artifacts under `/tmp/cusorl`.

## Modal Adapter Example

Use the dedicated adapter script in `examples/modal_qwen_adapter.py` to launch training
through a Modal function while still keeping the core logic importable:

```bash
source ~/.codex/modal.env
export MODAL_ENVIRONMENT=peyton-agents
uv run modal run examples/modal_qwen_adapter.py::main \
  --run-id qwen-modal-demo \
  --hf-model-id Qwen/Qwen2.5-0.5B \
  --episodes-per-iteration 2 \
  --max-iterations 1
```

You can also launch the same job from Python by passing a plain mapping into
`run_training_plan(...)`:

```python
from cusorl import run_training_plan

result = run_training_plan(
    {
        "tenant_id": "tenant-a",
        "project_id": "project-b",
        "base_model_family": "qwen2.5",
        "base_checkpoint_hash": "sha256:qwen2.5-0.5b",
        "run_id": "api-qwen-demo",
        "backend": "hf",
        "rollout_backend": "local",
        "hf_model_id": "Qwen/Qwen2.5-0.5B",
        "hf_device": "cpu",
        "episodes_per_iteration": 2,
        "max_iterations": 1,
        "workspace_root": "/tmp/cusorl",
    }
)
print(result.run_id, result.active_adapter_version, result.iterations)
```
