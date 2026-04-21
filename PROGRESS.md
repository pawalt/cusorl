# Progress Log

## Current Objective
Build the first working Monarch-first runtime slice: local, unit-testable run orchestration that produces and promotes LoRA-style adapter artifacts.

## 2026-04-21 01:16
Created the initial architecture docs so the team has a shared frame for control-plane vs. execution-plane boundaries.

## 2026-04-21 01:33
Adjusted the architecture around a single-cluster execution model with explicit async RL, reward pluggability, and RDMA-aware data movement assumptions.

## 2026-04-21 01:38
Captured version-control strategy: `jj` for local workflow, `uv` for isolation, and Modal-volume-based artifact storage.

## 2026-04-21 01:45
Initialized the Python repository scaffold and baseline CI, including:
- `uv` dependency/lint/test lifecycle
- Pydantic schema for adapter manifests
- Modal volume layout helpers
- initial tests for the schema and path conventions

## 2026-04-21 01:58
Shifted from docs-only work to execution implementation:
- started planning for non-Modal core modules first
- kept Modal integration intentionally minimal and injectable
- prepared to build registry, learner, and runner boundaries for deterministic local testing

## 2026-04-21 02:15
Added the first working core runtime slice:
- local rollout/trajectory types
- tiny policy learner with REINFORCE-style updates
- reward plugin protocol and keyword-based reward implementation
- filesystem artifact store for manifests, adapter weights, and run metrics
- adapter registry with lifecycle transitions
- experiment runner that executes full train cycles and writes artifacts
- demo entrypoint for a local run
- new unit tests for policy, registry transitions, and end-to-end run execution

## 2026-04-21 02:44
Completed the first full in-repo training behavior:
- fixed the end-to-end runner failure and made the local demo path reliable
- added algorithm-aware training modes (`basic`, `grpo`, `gspo`) in the learner
- made rollout grouping explicit in the runner for GRPO/GSPO style updates
- ensured adapter manifests include LoRA target modules and promotion updates now archive previous active candidates
- strengthened architecture docs with a local runtime implementation guide

## What Is Next
Next milestone is the Modal execution slice:
- wire a real `ModalRuntime` implementation for SGLang refresh hooks
- add dataset-backed rollout/reward fixtures for bigger local loops
- introduce learner artifact checkpoints with compatibility checks and resumability
- begin a Modal-clustered smoke test plan aligned to `multinode-training-guide` patterns
