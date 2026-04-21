# Control Plane And Data Plane

## Design rule

The framework should be built as two cooperating systems:

- a Monarch control plane
- a GPU execution plane

This prevents orchestration logic from being coupled to one training stack or one serving topology.

## Control plane responsibilities

The Monarch layer owns durable intent and state transitions.

### Core actors

#### TenantRouterActor

Responsibilities:

- authenticate tenant-scoped requests
- map tenants to projects, quotas, and queue partitions
- resolve the active adapter and active rollout config

#### ExperimentActor

Responsibilities:

- own the lifecycle of one RL run
- track run state: planned, warming, active, paused, failed, completed
- coordinate rollout, reward, and learner phases

#### SchedulerActor

Responsibilities:

- assign GPU budgets to tenants and runs
- partition a Modal cluster into learner, rollout, and optional utility node groups
- choose between synchronous and asynchronous RL execution modes
- gate admission to scarce multi-node training clusters

#### RolloutCoordinatorActor

Responsibilities:

- slice prompts into generation work units
- dispatch requests to one or more SGLang pools
- record per-request metadata needed for RL accounting
- coordinate adapter refreshes from learner output into rollout-serving nodes

#### RewardCoordinatorActor

Responsibilities:

- dispatch outputs to rule-based scorers, verifiers, reward models, or external sandbox-backed evaluators
- normalize rewards and attach provenance
- reject malformed or stale trajectories

#### ReplayBufferActor

Responsibilities:

- store episodes, token stats, rewards, and sampling metadata
- provide learner-ready minibatches
- enforce retention and dedup rules

This should be treated as a trajectory store first, not a classic off-policy replay system.

#### LearnerCoordinatorActor

Responsibilities:

- launch Megatron learner jobs on Modal clusters
- pass adapter init state and dataset shard references
- receive checkpoints, metrics, and failure signals

#### AdapterRegistryActor

Responsibilities:

- version adapter artifacts
- manage draft, candidate, active, and archived states
- publish adapter metadata to the serving plane

#### CheckpointPublisherActor

Responsibilities:

- atomically publish learner outputs
- validate adapter integrity
- make a promoted adapter visible to SGLang pools

## Data plane responsibilities

The data plane owns token generation, scoring, and parameter updates.

### Inference plane

SGLang pools should be modeled as external worker groups, not as control-plane actors.

Responsibilities:

- host shared base models
- load tenant LoRA adapters
- serve batched generation requests
- expose health, capacity, and adapter residency metrics
- receive adapter or weight refreshes from learner-side publication flow

There should be two serving modes:

- warm-pool mode for high-volume tenants
- on-demand mode for low-volume tenants

### Reward plane

This can be a mix of:

- lightweight deterministic verifiers
- tool-calling validators
- learned reward models
- offline evaluators
- external sandbox calls for environment interaction or code execution checks

The reward plane may run on CPU, single GPU, or small GPU meshes depending on the reward stack.

The key constraint is that reward execution is pluggable. Some reward functions will run locally in the cluster. Others will call out to external services or sandboxes and return structured traces.

### Learner plane

Megatron clusters should run as dedicated Modal clustered jobs.

Responsibilities:

- restore base model plus adapter init state
- consume rollout batches
- execute RL updates
- emit new adapter checkpoints and optimizer state
- publish adapter deltas or refresh artifacts back toward rollout-serving nodes

This is where tensor, pipeline, expert, and data parallelism belong.

The learner plane should be designed for asynchronous RL by default. Rollout generation should not have to stop every time the learner advances one version.

## Placement model

Use Modal's clustered containers as the physical placement boundary. Within that boundary:

- Monarch decides logical roles
- Megatron decides training process topology
- SGLang decides serving parallelism and request batching

The default assumption should be one Modal cluster per RL run, with different nodes in that cluster assigned to different duties.

### Pattern A: single cluster with partitioned node groups

Use one Modal cluster that contains:

- learner nodes running Megatron process groups
- rollout nodes running SGLang engines
- optional utility nodes or sidecars for coordination and reward helpers

This is the preferred starting point because it matches the likely product shape:

- learner and rollout tiers can share one cluster launch and one run lifecycle
- async RL becomes easier to express because both planes are active together
- RDMA can be used for the high-bandwidth communication paths inside the run

Within this pattern, learner and rollout are still separate logical planes. They simply share the same cluster envelope.

### Pattern B: split clusters

Use separate Modal clusters for learner and rollout when isolation, queueing, or fleet-level scheduling eventually requires it.

This should be treated as a later operational mode, not the design center for the first architecture.

## Network model

RDMA should be treated as a first-class data-plane primitive for the in-cluster topology.

Use cases:

- Megatron collective communication on learner nodes
- fast movement of refresh artifacts or adapter state to rollout nodes
- lower-overhead coordination between tightly coupled training and serving processes

The exact publication mechanism may still land on checkpoint manifests plus shared storage, but the design should assume the cluster fabric is good enough to support high-bandwidth refresh paths when needed.

## Async RL model

The framework should explicitly support asynchronous RL, similar to the shape already suggested by the local `slime` examples.

That means:

- rollout workers may continue generating against adapter version `A` while learner nodes produce `A+1`
- the registry must track which rollout pools are on which adapter version
- promotion from `A` to `A+1` is a controlled refresh, not an implicit global stop-the-world event

## Interface boundaries

The boundaries between planes should be explicit.

### Control plane to inference plane

Contract:

- generate with adapter version X
- return completion, token accounting, latency, server ID, and generation config hash

### Control plane to reward plane

Contract:

- score this trajectory with reward policy Y
- return reward components, normalization details, and validator traces
- allow the reward implementation to be local, remote, or sandbox-backed without changing the caller contract

### Control plane to learner plane

Contract:

- train adapter version X into version X+1 using batch set B and optimizer state S
- return checkpoint manifest, training metrics, and refresh metadata for rollout-serving nodes

## Recommended internal packages

```text
framework/
  control/
    tenant_router.py
    scheduler.py
    experiment.py
    rollout_coordinator.py
    reward_coordinator.py
    replay_buffer.py
    learner_coordinator.py
    adapter_registry.py
  runtime/
    modal_cluster.py
    sglang_pool.py
    megatron_job.py
  storage/
    trajectory_store.py
    checkpoint_store.py
    artifact_store.py
  schemas/
    tenant.py
    episode.py
    adapter.py
    reward.py
    training_job.py
```

## Key architectural decision

Monarch should orchestrate jobs and state transitions, but it should not be the high-throughput message bus for every token or every generated sequence. Bulk data should live in storage or queue systems that both the control plane and worker planes can reference by ID.
