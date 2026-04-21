# Progress Log

## 2026-04-21: Baseline Alignment

I confirmed the repo already has a clean Monarch-first control-plane with:

- `ExperimentRunner`
- registry/checkpoint persistence
- `RolloutBackend` and `ModalRuntime` boundaries
- resume checks for LoRA/config mismatch

This gave us a stable place to add real learner backends without changing orchestration logic.

## 2026-04-21: HF Learner Foundation

I replaced the initial Hugging Face learner draft with a tighter `HuggingFacePolicyLearner` that:

- loads a LoRA-wrapped base model through HF + PEFT
- implements protocol-compatible `train_step`, `serialize_state`, and `restore_state`
- supports `BASIC`, `GRPO`, and `GSPO` style advantage shaping
- persists checkpoints under an external checkpoint root with adapter + optimizer files

The class now returns deterministic metadata so `ExperimentRunner` can restore from explicit run directories.

## 2026-04-21: Rollout and Demo Wiring

I added:

- `LocalPolicyRolloutBackend` for direct learner generation
- `SglangRolloutBackend` usage from `demo.py`
- backend-aware CLI in `cusorl.demo` for:
  - simple policy flow
  - HF+LoRA flow
  - local generation or SGLang HTTP generation

`demo.py` now supports real model ids and LoRA knobs from flags.

## 2026-04-21: Documentation and Workflow

I added a concrete implementation blueprint for this phase in:

- `docs/09-hf-megatron-sglang-implementation.md`

and updated:

- `docs/06-version-control-and-dev-workflow.md` with practical `jj` cadence guidance
- `docs/README.md` with the new architecture-doc sequence

## 2026-04-21: Runability and Resume Hardening

I fixed the end-to-end training path and made it repeatable:

- corrected learner init ordering so HF seeding happens after torch is loaded
- made `serialize_state` write LoRA state to `adapter.bin` and optimizer state to `optimizer.pt`
- made resume robust to missing or mismatched learner checkpoints
- added format guards so Simple and HF learners do not cross-restore incompatible states

I also added/updated tests and verified real runtime behavior:

- `tests/test_huggingface_learner.py` now exercises actual `huggingface` load/serialize/restore
- `tests/test_experiment_runner.py` now checks checkpoint format mismatch errors
- `ruff` and full test suite are green
- local HF smoke run works via `uv run python -m cusorl.demo` against `Qwen/Qwen2.5-0.5B` with resume enabled

## 2026-04-21: Cross-Stack Resume Recovery

I separated startup behavior for resume and fresh-run recovery:

- checkpoint-resume flow still fails fast on hard format mismatches (`run checkpoint` + `STATE_FORMAT` conflict).
- non-resume startup now degrades safely: if the active adapter payload is missing or incompatible, the run seeds a fresh adapter version and continues.
- this preserves continuity across mixed learner experiments in shared base-model folders.

I also validated a concrete local training slice again:

- `uv run python -m cusorl.demo --backend hf --hf-model-id Qwen/Qwen2.5-0.5B --rollout-backend local --iterations 2 --batch-size 2 --algorithm grpo --run-id qwen2-real-smoke-v2 --base-model qwen2.5b --no-resume`
- output showed `active_adapter=qwen2-real-smoke-v2-iter002` after 2 iterations
