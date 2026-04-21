# Version Control And Dev Workflow

## Short answer

Use:

- `uv` for Python dependency and environment management
- `jj` for day-to-day version control
- Git as the remote interoperability layer

That is necessary, but not sufficient.

For this system, source code versioning and model artifact versioning must be separate concerns, even if the artifacts live on Modal volumes rather than in a separate external artifact product.

## What should be versioned in source control

Keep these in `jj`/Git:

- application source
- tests
- architecture docs
- `pyproject.toml`
- `uv.lock`
- config schemas
- small example fixtures
- infrastructure manifests
- migration files

Do not keep these in source control:

- base-model weights
- large checkpoints
- LoRA adapter binaries from real runs
- rollout traces at production scale
- Modal volume contents

## Recommended stack

### 1. Source control: `jj` with Git remote

Use `jj` as the local workflow and push to a normal Git remote.

Recommended practices:

- one repo for the framework code
- `jj` bookmarks for shared branches
- small logical changesets
- descriptive commit messages tied to architecture units

Why:

- `jj` gives you a better local history editing model
- Git remains the compatibility layer for GitHub and normal CI

## 2. Dependency management: `uv`

Use `uv` for:

- creating the environment
- locking dependencies
- running tests and scripts

Required files:

- `pyproject.toml`
- `uv.lock`

Rule:

- every committed dependency change updates the lockfile

## 3. Artifact versioning: Modal volumes plus manifests

This system needs a separate artifact/versioning layer for:

- base weights
- datasets
- LoRA adapters
- optimizer state
- checkpoint manifests
- evaluation summaries

Those should be versioned through the framework's adapter registry, not through Git.

Recommended pattern:

- store large artifacts on Modal volumes
- give every artifact a manifest with stable metadata
- record lineage in source-compatible JSON manifests
- reference volume paths and manifest IDs from code and run metadata

This fits the rest of the architecture well because the framework is already assuming Modal as the execution substrate. In practice, the persistent backing store for:

- base model weights
- dataset snapshots
- learner checkpoints
- promoted LoRA adapters

can just be well-structured paths on Modal volumes.

## 4. Schema and protocol versioning

The framework should explicitly version:

- adapter manifest schema
- episode schema
- reward trace schema
- internal RPC or job-spec formats

Recommended approach:

- add `schema_version` fields to persisted records
- keep migrations in the repo
- treat wire-format changes as reviewed API changes

This matters as much as code versioning. Without it, upgrades will break resumes and cross-version compatibility.

## 5. Release versioning

The framework should have explicit releases even before it is public.

Recommended release layers:

- repo release version for the framework
- schema version for persisted records
- runtime compatibility matrix for Megatron/SGLang/Modal integration

At minimum, every release should say:

- framework version
- supported base model families
- supported adapter manifest versions
- pinned Megatron and SGLang integration versions
- expected Modal environment and volume layout where relevant

## 6. Testing and CI workflow

Version control should enforce fast validation.

Recommended CI layers:

- unit tests on every change
- local integration-style tests in CI with fakes
- optional or scheduled Modal clustered validation jobs

Recommended repo automation:

- formatting and lint checks
- type checks where useful
- unit tests
- contract/schema tests

## Recommended repo layout

```text
repo/
  docs/
  src/
  tests/
  scripts/
  pyproject.toml
  uv.lock
  .gitignore
  .jj/
```

## Files to add early

- `.gitignore`
- `pyproject.toml`
- `uv.lock`
- `README.md`
- `docs/`
- `tests/`
- CI config

Optional but useful:

- `justfile` or `Makefile`
- pre-commit config
- typed config schema package

## What is "anything else needed?"

Yes. Beyond `uv` and Git/JJ, you also need:

- a manifest-based registry layer on top of Modal volumes
- schema versioning rules
- migration discipline for persisted state
- CI that exercises both local tests and real Modal validation

What you probably do not need:

- Git LFS for core training artifacts
- a complicated monorepo toolchain
- a heavyweight data-versioning layer on day one

## Recommended operating model

For this project, I would use:

1. `uv` for all Python env and dependency work
2. `jj` for all local version control work
3. GitHub as the Git remote and review surface
4. Modal volumes as the backing store for base weights, datasets, checkpoints, and adapters
5. a manifest-based registry layer that points at those volume paths
6. CI for unit tests first, Modal cluster tests second
7. per-run checkpoints in artifact storage for deterministic resume in `RunCheckpoint`

That is the smallest setup that still matches the needs of a real RL training framework rather than a normal Python app.

## Milestone checkpoint workflow

Use `jj` for frequent, reviewable checkpoints while implementing. A practical pattern is:

1. complete a slice (for example, schema + registry)
2. run `uv run ruff check .` and `uv run pytest`
3. create a `jj commit` with a domain-scoped message

Suggested early milestones:

- `foundation`: core schemas, artifact paths, and storage helpers
- `orchestration`: registry + run loop + runtime interfaces
- `algorithms`: `basic`/`grpo`/`gspo` branching in local learner
- `training-docs`: architecture docs aligned to this repository structure
- `smoke`: demo and local run validated in CI-style checks

Keep `jj` history and Git history conceptually separate:

- `jj` is where you move fast and reorganize safely
- GitHub (or any Git remote) is your durable collaboration boundary

### Additional operating defaults

Use this exact command stack during implementation:

1. `jj new -m "<short-feature>"` for local scratch work
2. `jj log` after each meaningful refactor to keep history understandable
3. `jj commit -m "feat(<area>): <what changed>"` when tests pass for a full slice

Checklist before each `jj commit`:

- `uv sync --group ml` only when the dependency set changed
- `uv run ruff check .`
- `uv run pytest`

This repo should keep source, tests, docs, and schemas under `jj`; artifact folders and runtime traces stay outside.
