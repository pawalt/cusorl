# Modal Run Example

This example is the minimal deployment adapter requested: core training stays in
`cusorl`, and Modal only runs an imported launch call.

For actual RL rollout, the repo now treats SGLang as the default transport for
HF-backed runs. The single-node adapter in `examples/modal_qwen_adapter.py` is
still useful as a host-integration smoke test, but the real trainer/rollout split
example is now `examples/modal_gsm8k_adapter.py`.

`modal run` still executes the entry module with your local Python environment to
register the app/function, so keep `cusorl` imports lazy in the remote worker path.
The image's `python_version` controls runtime execution only.

## Files

- `src/cusorl/launcher.py` defines `TrainingLaunchPlan` and `run_training_plan(...)`.
- `examples/modal_qwen_adapter.py` defines the Modal function and local entrypoint.

`run_training_plan(...)` is host-agnostic and can be used from plain Python code:

- services,
- Ray actors,
- torchrun entry scripts,
- notebooks,
- and Modal functions.

## Remote invocation

From the repository root:

```bash
source ~/.codex/modal.env
export MODAL_ENVIRONMENT=peyton-agents
# Optional, but required for private model access:
# modal secret create huggingface-secret HF_TOKEN=<your-token>
uv run modal run examples/modal_qwen_adapter.py::main \
  --run-id qwen-modal-demo \
  --hf-model-id Qwen/Qwen2.5-0.5B \
  --episodes-per-iteration 2 \
  --max-iterations 1
```

If you need to load private checkpoints or private Hugging Face datasets, create the `huggingface-secret` once in the environment and keep it available to the function. The adapter now attaches it directly to the Modal function.

## Local parity path

Use the same data model without Modal:

```python
from cusorl.launcher import run_training_plan

run_training_plan(
    {
        "tenant_id": "tenant-a",
        "project_id": "project-b",
        "base_model_family": "qwen2.5",
        "base_checkpoint_hash": "sha256:qwen2.5-0.5b",
        "run_id": "api-qwen-demo",
        "backend": "hf",
        "rollout_backend": "local",
        "hf_model_id": "Qwen/Qwen2.5-0.5B",
        "episodes_per_iteration": 2,
        "max_iterations": 1,
    }
)
```

This keeps Modal execution code small and replaceable while preserving
unit-testable core behavior in `cusorl`.

## Clustered trainer + rollout example

The clustered path mirrors the multinode guide more closely:

- rank 0 runs learner/orchestration
- rank 1 runs a real `sglang.launch_server`
- both nodes use `H100:8`
- Modal clustering is launched with `rdma=True`

Run it with:

```bash
source ~/.codex/modal.env
export MODAL_ENVIRONMENT=peyton-agents
uv run modal run examples/modal_gsm8k_adapter.py::main \
  --run-id gsm8k-sglang-cluster \
  --hf-model-id Qwen/Qwen2.5-0.5B \
  --max-examples 16 \
  --episodes-per-iteration 2 \
  --max-iterations 1
```

That example is the canonical Modal path for real SGLang-backed rollout.
