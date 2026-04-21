# Implementation Roadmap

## Guiding principle

Build in the order that reduces architectural regret:

- first prove the interfaces
- then prove the single-tenant runtime
- then prove the multitenant scheduler and adapter lifecycle

Do not start by building a fully general platform.

## Phase 0: architecture spike

Deliverables:

- this doc set
- canonical schemas for episodes, rewards, adapters, and jobs
- one reference base model family
- one reference RL algorithm
- testing strategy for unit, local-integration, and Modal-cluster validation

Exit criteria:

- clear decisions on adapter artifact format
- clear boundaries between Monarch, Megatron, and SGLang

## Phase 1: single-tenant vertical slice

Goal:

Run one tenant end-to-end with explicit but minimal orchestration.

Build:

- `ExperimentActor`
- `RolloutCoordinatorActor`
- `RewardCoordinatorActor`
- `LearnerCoordinatorActor`
- `AdapterRegistryActor`
- one SGLang serving pool
- one Megatron learner launcher
- a fully mockable runtime boundary around Modal, Megatron, and SGLang

Capabilities:

- create a run
- generate rollouts with one adapter
- score them
- launch one learner update
- publish a new adapter
- reload that adapter into SGLang
- run the full path under unit and local integration tests without requiring a live Modal cluster

Exit criteria:

- one adapter can move from `draft` to `candidate` to `active`
- a resumed run can continue from a learner checkpoint
- core actors can be validated in fast unit tests with fake runtimes and deterministic fixtures

## Phase 2: cluster-hardening

Goal:

Make the single-tenant path reliable under real Modal cluster conditions.

Build:

- durable state transitions
- idempotent job launching
- checkpoint publication guards
- health reporting from SGLang and learner jobs
- first-class Modal launcher interfaces for clustered runs
- integration tests that run real clustered jobs on Modal using this framework

Exit criteria:

- rollout server failure does not corrupt runs
- learner failure does not change active serving state
- cluster restarts do not lose run metadata
- a clustered smoke suite can prove end-to-end launch, refresh, and resume behavior on Modal

## Phase 3: LoRA productization

Goal:

Turn the technical stack into an adapter platform.

Build:

- adapter manifest validation
- promotion workflow
- shadow deployment
- rollback
- retention policies for checkpoints and optimizer state

Exit criteria:

- adapters are first-class product objects
- serving activation is decoupled from learner completion

## Phase 4: multitenant scheduling

Goal:

Support multiple tenants safely on shared infrastructure.

Build:

- `TenantRouterActor`
- `SchedulerActor`
- tenant-scoped queues and quotas
- adapter residency tracking in SGLang pools
- warm-pool versus cold-load policy

Exit criteria:

- multiple tenants can train and serve on the same base model family
- no tenant can access another tenant's adapters or trajectories
- hot tenants do not permanently starve cold tenants

## Phase 5: scale and specialization

Goal:

Improve efficiency once the control model is correct.

Build:

- topology selection logic for single-cluster partitioned mode versus split-cluster mode
- learner autoscaling policy
- rollout autoscaling policy
- popularity-aware adapter placement
- offline evaluation and canary promotion
- expanded Modal validation matrix across base models and cluster shapes

Exit criteria:

- the platform can choose cheaper topologies for small jobs
- hot adapters stay warm without constant churn

## Risks that should shape the build

### Risk 1: interface drift

If the schemas between rollout, reward, learner, and registry keep changing, the system will stall. Stabilize contracts early.

### Risk 2: control plane overreach

If Monarch actors start carrying bulk data instead of IDs and manifests, the control plane will become the bottleneck.

### Risk 3: adapter incompatibility

If Megatron training output and SGLang serving expectations diverge, the product will fail at the handoff point. Adapter manifests and validation need to be treated as core infrastructure.

### Risk 4: scheduler blindness

If the scheduler does not understand adapter locality and base-model affinity, GPU efficiency will collapse under multitenancy.

### Risk 5: colocated topology becoming permanent

Colocated rollout and training are useful for testing, but a serious multitenant system will usually want separate learner and serving pools.

### Risk 6: weak testability

If the control plane is tightly coupled to live Modal or live GPU services, development will slow down badly. Every actor and launcher boundary should have a mockable interface.

## Testing strategy

Testing should be part of the architecture, not an afterthought.

### Unit tests

The repo should make it easy to test:

- actor state machines
- scheduler decisions
- adapter registry transitions
- reward-plugin contracts
- learner and serving launcher request construction

These tests should run without Modal and without GPUs.

### Local integration tests

Add local integration tests for:

- fake rollout server plus fake learner launcher
- adapter publish and promotion flows
- pause, resume, and failure recovery

These should validate the control-plane composition with deterministic doubles.

### Modal integration tests

Once the framework exists, it should also be validated by real clustered jobs on Modal.

That suite should cover:

- clustered launch
- learner node and rollout node partitioning
- async RL run startup
- adapter refresh into rollout-serving nodes
- checkpoint and resume behavior

The local `monarchlearning` and `multinode-training-guide` repos already point to the right pattern: fast tests locally, then proof by running real clustered jobs on Modal.

## Recommended first implementation targets

If we continue from docs into code, the first concrete build targets should be:

1. schema package for episodes and adapter manifests
2. adapter registry with state machine
3. mockable Modal runtime and cluster launcher interfaces
4. SGLang pool manager abstraction
5. Megatron learner job launcher abstraction
6. single-tenant experiment actor that ties them together
7. Modal clustered smoke tests for the first vertical slice

That order forces the critical interfaces to become real before the system grows sideways.
