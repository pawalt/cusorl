# Repository Agent Notes

These instructions are specific to work inside `cusorl`.

## Core Expectations

- Use `jj` for local version control work.
- Use `uv` for dependency management and command execution.
- Keep the core system importable. Do not build features only through ad hoc CLI glue.
- Keep the Modal layer thin. Most logic should live in `src/cusorl`, not in Modal adapter files.
- Prefer testable Python modules over runtime-only code paths.

## Runtime Direction

- Assume SGLang is the default rollout path for HF-backed runs.
- Treat LoRA support as a first-class requirement, especially for future multitenant training.
- Preserve the Monarch orchestration boundary:
  - registry
  - artifact lifecycle
  - run checkpoints
  - rollout/learner separation

## Modal Conventions

- When interacting with Modal in this environment:
  - `source ~/.codex/modal.env`
  - `export MODAL_ENVIRONMENT=peyton-agents`
- Prefer `uv run modal ...` over any globally installed `modal`.
- Clean up superseded Modal apps and runs once a newer run replaces them.
- For distributed examples, keep training and inference roles separate and explicit.

## Logging and Progress

- Keep `PROGRESS.md` updated.
- `PROGRESS.md` should be human readable:
  - dated headers
  - short explanations
  - meaningful verification notes
- Do not turn `PROGRESS.md` into a raw command log.

## Testing and Validation

- Add or update tests for any behavior moved into `src/cusorl`.
- Run focused tests during iteration and broader checks at milestones.
- Prefer real verification when practical:
  - local smoke runs
  - Modal smoke runs
  - log confirmation of adapter loading, rollout generation, and iteration metrics

## Documentation

- Keep `README.md` aligned with what actually works today.
- Do not describe Megatron-LM as implemented unless the backend really exists in code.
- Mark planned architecture separately from shipped functionality.

## Version Control Cadence

- Commit with `jj` at meaningful milestones, especially after tests pass.
- Keep commit messages short and specific.
- If publishing is requested, push the relevant `jj` history to the Git remote after the local state is committed.
