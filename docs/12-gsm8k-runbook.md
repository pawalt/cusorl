# GSM8K Runbook

This runbook shows exactly how GSM8K-like tasks map into the existing training contract.

## Reward and task wiring

`ExperimentRunner` treats reward as a pluggable function:

1. It takes each sampled output (`RolloutChoice`).
2. It calls `reward_function.score(prompt, action, metadata)`.
3. It records the returned scalar into `RolloutEpisode.reward`.
4. Learners read `reward` and optimize LoRA adapters with GRPO/GSPO/BASIC.

The current default reward in `run_training(...)` for `backend="hf"` is a keyword toy task, not GSM8K.

For GSM8K-style numeric answers use:

```python
from cusorl.rewards import NumericAnswerReward
reward = NumericAnswerReward(expectations={"prompt text": "#### 4"})
```

## Build GSM8K prompts and answer map

Use:

```python
from cusorl import build_gsm8k_task_bundle

prompts, target_actions, expectations = build_gsm8k_task_bundle(
    max_examples=16,      # sample size for smoke/test
    split="train",
    seed=7,
)
```

`prompts` are formatted with a strict prompt style:

- includes `#### <number>` requirement in instructions.
- `expectations` is a prompt->numeric-string map.
- `target_actions` is a required placeholder tuple for run metadata.

## Local importable run

```python
from cusorl import (
    TrainingOptions,
    NumericAnswerReward,
    build_gsm8k_task_bundle,
    run_training,
)

prompts, target_actions, expectations = build_gsm8k_task_bundle(
    max_examples=16,
    split="train",
    seed=17,
)

result = run_training(
    options=TrainingOptions(
        tenant_id="gsm8k-tenant",
        project_id="gsm8k-project",
        base_model_family="qwen2_5_0_5b",
        base_checkpoint_hash="sha256:qwen2.5-0.5b",
        run_id="gsm8k-local-smoke",
        algorithm="grpo",
        episodes_per_iteration=2,
        max_iterations=2,
        backend="hf",
        rollout_backend="local",
        hf_model_id="Qwen/Qwen2.5-0.5B",
        prompts=prompts,
        target_actions=target_actions,
    ),
    reward_function=NumericAnswerReward(expectations=expectations, default=0.0),
)
```

## Modal example

There is a dedicated Modal entrypoint that keeps model orchestration in `cusorl` and only
builds task/reward data inside the worker:

```bash
source ~/.codex/modal.env
export MODAL_ENVIRONMENT=peyton-agents
uv run modal run examples/modal_gsm8k_adapter.py::main \
  --run-id gsm8k-qwen6b \
  --hf-model-id Qwen/Qwen2.5-0.6B \
  --hf-device cpu \
  --max-examples 16 \
  --episodes-per-iteration 2 \
  --max-iterations 2
```

If `datasets` is unavailable in the environment, pass `--dataset-path` with a local JSON/JSONL
file containing `question` and `answer` records.
