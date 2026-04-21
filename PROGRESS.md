# Progress Log

## 2026-04-21: Verified Clustered Modal GSM8K Run on Qwen2.5-0.5B

The clustered Modal example now completes a real end-to-end run with the shape you asked for:

- rank 0 trains with the Hugging Face LoRA learner
- rank 1 serves generation through a real `sglang.launch_server`
- promoted adapters are loaded dynamically into SGLang from the shared artifact workspace

Two Modal-specific coordination bugs had to be fixed to make this stable:

- the rollout node now stages each LoRA adapter into local ephemeral storage before calling `/load_lora_adapter`, which avoids `modal.Volume.reload()` conflicts from SGLang keeping files open on the shared volume
- the rollout watcher now ignores its own `.ack.json` files instead of trying to treat them as adapter-load requests

I verified the distributed path with a completed remote run:

- app: `ap-A6c7likmWpTs98AaVZqLQO`
- run id: `gsm8k-sglang-smoke-h100x8-12`
- model: `Qwen/Qwen2.5-0.5B`
- hardware shape: clustered `H100:8` with `rdma=True`

Observed result from the Modal logs:

- SGLang loaded promoted adapter `gsm8k-sglang-smoke-h100x8-12-iter001`
- trainer emitted `iteration_metric` for iteration 1
- run completed with:
  - `state=completed`
  - `iterations=1`
  - `active_adapter_version=gsm8k-sglang-smoke-h100x8-12-iter001`

The logged metric for this smoke run was:

- `mean_reward=0.0`
- `loss=0.0`
- `sample_count=1`

This is a minimal correctness run, not yet a quality-learning run. The infrastructure now demonstrates that Monarch orchestration, HF LoRA training, shared artifacts, and SGLang rollout all work together inside the clustered Modal topology.

## 2026-04-21: SGLang-First Rollout Path + Clustered Modal Adapter

I moved the real training path toward the topology you asked for:

- HF-backed runs now default to SGLang rollout unless a caller explicitly asks for local rollout.
- `SglangRolloutBackend` now speaks SGLang-style `/generate` and `/v1/completions` payloads and carries adapter identity through `lora_path`.
- `HuggingFacePolicyLearner.serialize_state(...)` now emits a PEFT adapter directory (`adapter_peft`) in addition to the internal checkpoint payload, so SGLang can load promoted LoRAs directly from the shared artifact workspace.

I also replaced the deleted GSM8K Modal example with a real clustered shape:

- rank 0 runs training
- rank 1 runs a real `sglang.launch_server`
- promoted adapters are synchronized through the shared artifact volume and dynamically loaded into SGLang via `/load_lora_adapter`

This is no longer the fake local HTTP adapter path for the Modal example. The lightweight `sglang_http_server.py` remains only as a test double.

Validation on the local repo:

- `uv run ruff check src tests examples`
- `uv run pytest -q`

Result:

- lint passes
- `38 passed, 1 skipped`

Modal verification status for the clustered adapter:

- first `H100:8`-disabled clustered attempt exposed a real SGLang runtime issue: `sgl_kernel` on Hopper required `libnuma.so.1`
- I updated the image to include the low-level packages used in the multinode guide (`libnuma1`, `libibverbs*`, `libhwloc15`, `libnl-route-3-200`)
- reran the clustered job with `gpu="H100:8"` and `rdma=True`
- that rerun is intended to verify SGLang kernel initialization plus dynamic LoRA load on the rollout node

## 2026-04-21: Startup Adapter Reload for Fresh SGLang Servers

The clustered Modal shape exposed a real coordination bug between the trainer and rollout server. When a run reused an already-active adapter from the registry, the learner state restored correctly, but a freshly started SGLang server had never seen that adapter. The first rollout call therefore failed even though the registry state looked valid.

I fixed this in `ExperimentRunner` by refreshing the active adapter into the execution runtime whenever a run:

- resumes from an active manifest,
- restores from a run checkpoint,
- or reuses an existing compatible active adapter on a fresh startup.

I also added test coverage to separate two different behaviors:

- incompatible or incomplete active state falls back to a fresh seed adapter,
- compatible active state is reloaded into serving before the next rollout iteration begins.

Validation:

- `uv run ruff check src tests examples`
- `uv run pytest -q`

Result:

- lint passes
- `39 passed, 1 skipped`

## 2026-04-21: Modal Run Logging + HF Secret Wiring

I added explicit training telemetry to the Modal runtime path so runs now emit meaningful progress in the Modal logs:

- startup summary, run config, and run completion lines
- per-iteration JSON metric lines and human-readable loss/reward lines
- Hugging Face model/tokenizer bootstrap logs in `HuggingFacePolicyLearner` to surface download/setup progress

I also wired `examples/modal_qwen_adapter.py` to run under the `huggingface-secret` Modal secret and print whether `HF_TOKEN` is present in the container at runtime.

I validated this with a remote run:

```bash
uv run modal run examples/modal_qwen_adapter.py::main --run-id qwen-modal-logcheck --hf-model-id Qwen/Qwen2.5-0.5B --hf-device cpu --episodes-per-iteration 2 --max-iterations 1
```

Result:
- logs show tokenizer/model download events
- `HF_TOKEN` was detected and logged
- run finished with `state=completed` and `iterations=1`

## 2026-04-21: Modal CLI Installed in uv Environment

I added `modal` to the project `dev` dependency group and synced the lockfile so the local CLI comes from the uv environment (`.venv/bin/modal`).

Verification:

- `uv run modal --version` now returns `1.4.2`.
- `uv run modal run examples/modal_qwen_adapter.py::main --help` prints CLI usage without touching a globally installed `modal`.

Command pattern to ensure local CLI usage:

```bash
cd /home/ec2-user/projects/cusorl
uv run modal run examples/modal_qwen_adapter.py::main --help
```

## 2026-04-21: Modal CLI Import Boundary Fixed + Verified Qwen Run

I fixed the adapter so `uv run modal run ...` can execute under the local CLI interpreter without importing
`cusorl` at module import time. The Modal entrypoint now keeps imports of `cusorl` inside the remote worker,
which avoids the local Python 3.9 import path issue and keeps the adapter thin.

I validated a real end-to-end remote call with:

- `source ~/.codex/modal.env`
- `export MODAL_ENVIRONMENT=peyton-agents`
- `uv run modal run examples/modal_qwen_adapter.py::main --run-id qwen2.5-0.5b-modal-smoke --max-iterations 1 --episodes-per-iteration 1 --hf-generation-max-new-tokens 8`

The run returned a completed `RunResult` with `run_id=qwen2.5-0.5b-modal-smoke` and one RL iteration.

I also fixed the function resource contract by setting a valid `ephemeral_disk` for this Modal environment.

## 2026-04-21: Reintroduced Typed Launch Plan in Modal Adapter

I restored the typed plan construction in the Modal adapter entrypoint:

- `main()` now builds `TrainingLaunchPlan` directly (typed surface remains).
- the plan is serialized to a transport payload via a dedicated `to_payload()` helper.
- the remote function still receives a serializable mapping and calls `run_training_plan(...)`.

This keeps your type-safe API preference while preserving successful remote deserialization in Modal.

## 2026-04-21: Host Launch Helpers + Modal Adapter Example

I added an importable host-layer API in `src/cusorl/launcher.py` so callers can launch runs without importing Modal:

- `TrainingLaunchPlan` now normalizes payloads (including prompt/action/lora-module lists).
- `run_training_plan(...)` now wires a `TrainingLaunchPlan` into `run_training(...)` and supports payload or typed input.

I added a concrete Modal adapter example in `examples/modal_qwen_adapter.py` and the associated plan:

- deploy-only glue now lives in the example adapter,
- core orchestrator still owns algorithm, resume, registry, and checkpoint behavior,
- modal function uses mounted workspace (`/workspace`) plus `cusorl-artifacts` volume and returns `RunResult` JSON.

I also added tests for payload normalization and the launch helper and updated docs to show local-vs-Modal parity paths.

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

## 2026-04-21: API-First Launch Path

I moved control of run launches out of CLI-only behavior into a programmatic API surface. `run_training(...)` now builds and executes `RunSpec` internally, wires learner/backends/reward/runner dependencies, and returns the same `RunResult` object as the CLI flow. The CLI in `src/cusorl/demo.py` now acts as a thin option-mapping layer.

I also added tests around this API to keep it safe without the CLI:

- `test_run_training_from_options_works` exercises default dependency construction and verifies active manifest publication.
- `test_run_training_with_explicit_run_spec_and_components` validates the injection path for custom learners and backends.
- `test_run_training_rejects_run_spec_without_dependencies` locks in required behavior when callers pass explicit specs.

I ran `run_training` directly from Python against a real Hugging Face checkpoint (`Qwen/Qwen2.5-0.5B`) on CPU with LoRA, and got a completed run with an active `qwen-import-demo-iter001` adapter. The same path also works through `uv run python -m cusorl.demo`.

## 2026-04-21: Dedicated Deployment Adapter Design

I added a focused architecture doc that defines a dedicated deployment adapter boundary for Modal:

- core execution remains importable Python (`cusorl`) with no Modal imports required,
- adapter layer is responsible only for run packaging, Modal entrypoints, and status/result plumbing,
- Modal remains a very thin launch surface that calls existing `run_training(...)` contracts rather than owning algorithm logic.

The new doc is:

- `docs/10-dedicated-deployment-adapter.md`

I also added it to the docs reading sequence in `docs/README.md`.

Validation for this step:

- `uv run ruff check src tests`
- `uv run pytest -q`

Result: all checks passed.

## 2026-04-21: Host-Driven Modal Execution

I aligned the code with your assumption that deployment is external and Modal is just the execution host (like `torchrun`).

- introduced `src/cusorl/platform/runtime.py` with `ExecutionRuntime` + `NoopExecutionRuntime`.
- updated core runner and API to depend on `ExecutionRuntime` (generic callbacks) instead of Modal-named contracts.
- kept `src/cusorl/platform/modal.py` only as a compatibility shim aliasing old names.
- updated runtime docs (`docs/07`, `docs/08`, `docs/10`) to describe host-driven execution where the Modal function simply calls `run_training(...)`.
- added `tests/test_platform_runtime.py` coverage for the new execution runtime contract and shim.

Validation:

- `uv run ruff check src tests`
- `uv run pytest -q`

Result: all checks passed.

## 2026-04-21: Modal Adapter Import Crashloop Stabilized

I reproduced the crashlooping behaviour and traced it to two local entrypoint issues:

- Modal SDK in this workspace is `1.4.2`, which does not expose `modal.gpu`, so importing `modal.gpu` at module import time crashes app startup.
- A stale cached Modal app version still used an older mount where `cusorl` imports were resolved too early, causing `ModuleNotFoundError` at deployment time.

I switched the adapter to the string-based `gpu` argument (`"H100"`), removed the `modal.gpu` import, and kept the Modal layer thin so core logic remains importable.

I re-ran the end-to-end GSM8K run to validate:

- command: `uv run modal run examples/modal_gsm8k_adapter.py::main --run-id gsm8k-qwen-verify-3 --hf-model-id Qwen/Qwen2.5-0.5B --hf-device cpu --episodes-per-iteration 1 --max-iterations 1 --max-examples 2`
- output now shows startup, Hugging Face dataset/model download traces, and iteration metrics in-app logs.
- result: completed `RunResult` with `state=completed`, `iterations=1`, and a promoted adapter version.

I also checked `modal app logs` on the run and confirmed logs were emitted from a successful training flow.

## 2026-04-21: GSM8K `hf://` Dataset Reference Support

I fixed dataset loading so the Modal GSM8K adapter accepts `--dataset-path hf://datasets/...` again and resolves it to Hugging Face dataset loading instead of treating it as a local file path.

Regression coverage now includes:

- `test_parse_remote_dataset_reference`
- `test_build_gsm8k_task_bundle_from_local_json`

Validation run:

- command: `uv run modal run examples/modal_gsm8k_adapter.py::main --run-id gsm8k-qwen-verify-5 --hf-model-id Qwen/Qwen2.5-0.5B --dataset-path hf://datasets/openai/gsm8k --episodes-per-iteration 1 --max-iterations 1 --max-examples 2`
- result: completed training run with model download traces, dataset download traces, and iteration metric output.
