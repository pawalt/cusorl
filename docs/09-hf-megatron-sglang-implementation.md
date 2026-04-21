# HF + Megatron + SGLang Implementation Blueprint

This document translates the architecture into concrete implementation boundaries for this repo.

## Scope for this phase

This phase intentionally avoids large changes to Monarch core.

- Keep runner, registry, and checkpoints in the Monarch layer.
- Keep learner optimization and generation in `learning`.
- Keep serving transport in `serving`.
- Keep Modal notifications and lifecycle hooks in `platform`.

The objective is to make local execution realistic while preserving a small, testable Modal boundary.

## Control-plane layout

Current runtime path for one run:

```text
RunSpec -> ExperimentRunner
  -> rollout backend (table policy or local HF generate or SGLang)
  -> reward function
  -> learner.train_step (table policy or HF+LoRA)
  -> manifest + checkpoint serialization
  -> registry promotion + modal callback
  -> checkpoint write for resume
```

No control-plane loop should execute model inference at high volume directly.

## Backend contracts

### `LearnerProtocol`

Any learner used by `ExperimentRunner` must support:

- `set_learning_rate`
- `set_seed`
- `train_step`
- `serialize_state(checkpoint_root=...)`
- `restore_state(state, checkpoint_root=...)`

`checkpoint_root` is the one new contract that allows external file emission.
`SimplePolicyLearner` writes a compact JSON payload; `HuggingFacePolicyLearner` writes
`adapter.bin` + `optimizer.pt` into that root and returns file names in metadata.

### `RolloutBackend`

Any rollout backend must expose:

- `generate(prompts, adapter_version, iteration) -> list[RolloutChoice]`

Implementations currently available:

- `ToyRolloutBackend` (table policy sample, local deterministic)
- `LocalPolicyRolloutBackend` (delegates to learner `generate`)
- `SglangRolloutBackend` (HTTP adapter to SGLang endpoints)

## HF/LoRA learner contract (`HuggingFacePolicyLearner`)

- Base model loaded through `transformers.AutoModelForCausalLM`.
- LoRA adapters created through PEFT.
- Only adapter parameters are optimized.
- `train_step` computes action token token-log-likelihood and applies GRPO/GSPO grouping logic:
  - `BASIC`: running-baseline style control variate.
  - `GRPO`: reward normalization by grouped prompt variance.
  - `GSPO`: normalized reward with simple KL proxy clip.
- `serialize_state`:
  - returns manifest metadata (`format`, file names, lora hyperparams)
  - writes adapter and optimizer state under checkpoint root.
- `restore_state`:
  - validates format
  - loads adapter + optimizer payloads from checkpoint root
  - restores seed / learning rate if stored in state metadata.

## Serving model

This blueprint separates serving transport from training:

- local phase: `LocalPolicyRolloutBackend` calls learner generation directly.
- cluster phase: `SglangRolloutBackend` calls SGLang HTTP completion endpoint.

For a true multitenant deployment, SGLang must become version-aware and receive adapter IDs, not raw weight paths.

## Resume model

- Candidate and active manifests write to `ModalArtifactStore` as before.
- Each run checkpoint stores:
  - `active_adapter_version`
  - `iterations`
  - LoRA topology in run spec.
- Resume checks for matching:
  - run_id and algorithm
  - LoRA hyperparameters
  - base model family/checkpoint hash
  - seed

## Data contracts to keep stable

- `RolloutChoice` and `RolloutEpisode` remain the boundary between rollout and learner.
- Learner checkpoint payload contract:
  - `"format": "huggingface_lora_v1"` for LoRA learner.
  - `"checkpoint_files": {"adapter":"adapter.bin", "optimizer":"optimizer.pt"}`.
  - `"state_meta": { ... }`.
- `RunSpec` still carries: target_modules, rank, alpha, dropout, algorithm, and thresholds.

## Local command to run real HF training

Use this while dependencies are available:

```bash
uv sync --group ml
uv run python -m cusorl.demo \
  --backend hf \
  --hf-model-id Qwen/Qwen2.5-0.5B \
  --rollout-backend local \
  --iterations 2 \
  --batch-size 3 \
  --algorithm grpo \
  --run-id qwen-local-grpo \
  --learning-rate 1e-4
```

That command exercises:

- real model load
- LoRA adapter initialization
- local rollout generation
- reward shaping
- `train_step`
- checkpoint write/restore path

If you want a larger model family (e.g. around 0.6B), change `--hf-model-id` and reduce
`--max-sequence-length`/`--batch-size` to control memory use.

## Programmatic entrypoint

The CLI now delegates into a small Python API so orchestration work can be launched from
application code and tests:

```python
from cusorl import TrainingOptions, run_training

result = run_training(
    options=TrainingOptions(
        tenant_id="tenant-1",
        project_id="project-a",
        base_model_family="glm47",
        base_checkpoint_hash="sha256:demo",
        run_id="api-run-1",
        backend="hf",
        hf_model_id="Qwen/Qwen2.5-0.5B",
        max_iterations=2,
    )
)
```

When `run_spec` is built in-process, callers can inject custom learner, rollout, and reward
components directly. This enables multitenant orchestration layers to fully own scheduling
and service lifecycle without depending on CLI behavior.

## Next implementation slice

1. Add explicit artifact validation before promotion (small signature-level checks).
2. Add smoke route that writes the same checkpoint contract from both simple and HF learners.
3. Add Modal-backed runner implementation that uses:
   - a learner launcher role
   - a sglang pool role
   - async status polling
4. Add an optional experiment service that maps external job requests to `RunSpec` documents.
