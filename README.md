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
