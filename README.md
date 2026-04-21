# cusorl

`cusorl` is an importable reinforcement learning training framework built around:

- Monarch-style orchestration and artifact/version management
- LoRA-based policy training
- SGLang for rollout generation
- Modal as a thin deployment/runtime layer

Today the implemented learner backend is Hugging Face + PEFT LoRA. Megatron-LM remains a planned backend, not a shipped one.

## Current Status

What works now:

- importable Python API for launching runs
- run registry, adapter lifecycle management, and resume/checkpoint flow
- HF LoRA learner with GRPO / GSPO-style algorithm selection in the orchestration layer
- SGLang-first rollout path for HF-backed runs
- clustered Modal example with:
  - training on rank 0
  - real `sglang.launch_server` on rank 1
  - dynamic LoRA adapter loading into SGLang

Verified remote run:

- model: `Qwen/Qwen2.5-0.5B`
- task: GSM8K smoke run
- topology: clustered Modal, `H100:8`, `rdma=True`
- result: completed one real training iteration end to end

See [PROGRESS.md](./PROGRESS.md) for the running implementation log and [docs/README.md](./docs/README.md) for the architecture docs.

## Quick Start

```bash
uv sync
uv run pytest -q
```

Modal access in this environment:

```bash
source ~/.codex/modal.env
export MODAL_ENVIRONMENT=peyton-agents
```

## Programmatic API

Use the package directly from Python:

```python
from cusorl import TrainingOptions, run_training

result = run_training(
    options=TrainingOptions(
        tenant_id="tenant-1",
        project_id="project-a",
        base_model_family="qwen2_5_0_5b",
        base_checkpoint_hash="hf:Qwen/Qwen2.5-0.5B",
        run_id="api-demo",
        algorithm="grpo",
        backend="hf",
        rollout_backend="sglang",
        rollout_sglang_endpoint="http://127.0.0.1:30000",
        hf_model_id="Qwen/Qwen2.5-0.5B",
        hf_device="cuda",
        max_iterations=1,
        episodes_per_iteration=2,
    )
)

print(result.run_id, result.active_adapter_version, result.state)
```

There is also a host-side launch helper:

```python
from cusorl import TrainingLaunchPlan, run_training_plan

plan = TrainingLaunchPlan(
    run_id="launch-plan-demo",
    backend="hf",
    rollout_backend="local",
    hf_model_id="Qwen/Qwen2.5-0.5B",
    hf_device="cpu",
    max_iterations=1,
    episodes_per_iteration=1,
)

result = run_training_plan(plan)
print(result.run_id, result.iterations)
```

## Local HF Smoke Run

```bash
uv sync --group ml
uv run python -m cusorl.demo \
  --backend hf \
  --hf-model-id Qwen/Qwen2.5-0.5B \
  --rollout-backend local \
  --iterations 2 \
  --batch-size 2 \
  --algorithm grpo
```

## Clustered Modal GSM8K Example

The main distributed example is [examples/modal_gsm8k_adapter.py](./examples/modal_gsm8k_adapter.py).

It launches:

- rank 0: trainer
- rank 1: SGLang inference server

Example invocation:

```bash
source ~/.codex/modal.env
export MODAL_ENVIRONMENT=peyton-agents

uv run modal run examples/modal_gsm8k_adapter.py::main \
  --run-id gsm8k-sglang-demo \
  --hf-model-id Qwen/Qwen2.5-0.5B \
  --max-examples 2 \
  --episodes-per-iteration 1 \
  --max-iterations 1
```

This example is configured for clustered Modal execution with `H100:8` and `rdma=True`.

## Repository Layout

- [src/cusorl](./src/cusorl): core package
- [examples](./examples): runnable adapters and demos
- [tests](./tests): unit tests
- [docs](./docs): architecture and planning docs
- [PROGRESS.md](./PROGRESS.md): human-readable implementation log

## Development Workflow

- use `uv` for environments and locking
- use `jj` for local version control
- keep the Modal layer thin; core logic belongs in the package
- prefer importable APIs over CLI-only entrypoints
- keep HF + SGLang paths well covered with tests

## Near-Term Roadmap

- improve reward/task quality beyond smoke validation
- add better GSM8K-specific reward shaping and evaluation reporting
- keep hardening SGLang rollout orchestration for longer-running jobs
- add a real Megatron-LM learner backend behind the same orchestration surface
