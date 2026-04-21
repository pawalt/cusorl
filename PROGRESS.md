# Progress

## Current Objective
Build a working Monarch-first training slice where most logic is local, testable code, while Modal-facing hooks remain thin.

## What Is Working

- Core local RL loop is complete:
  - rollout interface
  - reward scoring
  - policy learner (basic/GRPO/GSPO)
  - adapter manifest registry
  - filesystem-backed artifact store
  - run orchestration and promotion transitions
- The first end-to-end local training demo runs and writes candidate + active adapter artifacts.
- Modal integration is still protocol-based and no larger than boundary callbacks (`refresh_adapter`, `publish_metrics`).
- Resume is now artifact-driven:
  - each iteration writes a `RunCheckpoint`
  - runner restores learner state and resumes at `next_iteration` when `run_id` matches an existing checkpoint
  - config mismatches (base model family, LoRA rank/alpha/dropout, seed, algorithm, active state) fail fast

## What Changed In This Milestone

- Added `RunCheckpoint` model and checkpoint persistence in `ModalArtifactStore`.
- Added resume-aware runner path (`ExperimentRunner._get_or_resume`) with learner state restoration.
- Added checkpoint validation before resume and per-iteration checkpoint writes.
- Added checkpoint path layout to match run-scoped checkpoint roots from volume layout.
- Extended demo CLI with:
  - `--workspace-root`
  - `--resume / --no-resume`
- Added regression tests:
  - resume continuation
  - checkpoint mismatch rejection
  - algorithm mismatch rejection
  - seed mismatch rejection
  - runtime callback recordings
  - run checkpoint round-trip

## Immediate Next Milestone

- Add a thin, documented real `platform` implementation path that maps callback contracts to Modal deployment behavior without changing Monarch core interfaces.
- Add a compact integration scenario for mixed `GRPO` and `GSPO` sweeps with separate run namespaces.
- Keep the same loop working and add more confidence checks around prompt-group shaping and candidate version naming.
