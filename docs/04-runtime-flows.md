# Runtime Flows

## 1. Training run creation

```text
Client/API
  -> TenantRouterActor
  -> ExperimentActor
  -> SchedulerActor
  -> AdapterRegistryActor
  -> LearnerCoordinatorActor / RolloutCoordinatorActor
```

Detailed flow:

1. A tenant requests a new RL run against adapter version `A`.
2. `TenantRouterActor` resolves tenant identity, quotas, and base model family.
3. `ExperimentActor` creates run metadata and desired topology.
4. `SchedulerActor` allocates rollout capacity and, when needed, a learner cluster slot.
5. `AdapterRegistryActor` resolves the starting adapter artifact and compatible serving targets.
6. The run enters `warming` and begins preparing serving and training resources.

## 2. Rollout generation

```text
Prompt batch
  -> RolloutCoordinatorActor
  -> SGLang pool with base model + adapter A
  -> trajectory store
```

Requirements:

- every request carries tenant ID, adapter version, generation config, and trace ID
- every response returns token counts, timing, and server identity
- generation outputs are immutable once written to the trajectory store

Important design choice:

SGLang should receive adapter version IDs, not raw filesystem paths from random callers. Adapter resolution should happen through the registry and serving control path.

## 3. Rewarding and validation

```text
trajectory store
  -> RewardCoordinatorActor
  -> verifiers / reward models / tools
  -> scored trajectory store
```

Scored trajectories should include:

- raw output
- parsed output
- scalar reward
- reward component breakdown
- verifier traces
- prompt and policy metadata

The learner should consume fully scored trajectories, not ad hoc scalar side channels.

## 4. Learner update

```text
scored trajectory batches
  -> LearnerCoordinatorActor
  -> Modal clustered Megatron job
  -> new adapter checkpoint
  -> rollout refresh metadata
```

Detailed flow:

1. `LearnerCoordinatorActor` materializes a learner job spec.
2. Modal allocates a clustered Megatron job.
3. Megatron restores the shared base model and adapter `A`.
4. The learner consumes scored batches from storage references.
5. The learner writes adapter `A+1`, metrics, and optional optimizer state.
6. `CheckpointPublisherActor` validates and publishes the candidate artifact.
7. Rollout-serving nodes are told whether to preload `A+1`, shadow it, or stay on `A`.

## 5. Adapter promotion into serving

```text
candidate adapter
  -> AdapterRegistryActor
  -> serving refresh command
  -> SGLang pool loads adapter A+1
  -> active traffic switches
```

Promotion should support:

- eager preload before traffic shift
- shadow evaluation
- percentage-based cutover
- instant rollback to the previous active version

In the default async design, not every rollout node switches at once. The system should tolerate mixed adapter residency during controlled promotion.

## 6. Pause and resume

Pause flow:

1. `ExperimentActor` marks the run as pausing.
2. Rollout submission stops.
3. In-flight scoring finishes.
4. The learner completes the current safe checkpoint boundary.
5. Registry and scheduler update the run to `paused`.

Resume flow:

1. `ExperimentActor` resolves the last resumable checkpoint.
2. Scheduler reacquires serving and learner capacity.
3. Rollout and learner state resume from the recorded run manifest.

## 7. Failure and recovery

### Rollout pool failure

Expected behavior:

- mark the pool degraded
- retry on another pool if the adapter is available
- avoid duplicate trajectory writes with idempotency keys

### Reward worker failure

Expected behavior:

- retry scoring from immutable trajectory input
- preserve reward provenance so partial retries are safe
- preserve the same interface whether the reward implementation is local or sandbox-backed

### Learner failure

Expected behavior:

- fail the current learner attempt
- keep the last published adapter unchanged
- allow retry from the most recent valid checkpoint

### Registry or publication failure

Expected behavior:

- never expose a partially published adapter as active
- require manifest plus artifact validation before promotion

## 8. Telemetry flow

Every plane should emit metrics, but the dimensions must line up:

- tenant ID
- project ID
- run ID
- base model family
- adapter version
- serving pool ID
- learner job ID
- adapter residency version on each rollout pool

Without this, the multitenant scheduler will become blind.

## 9. Cluster-level async loop

The default runtime loop should look like this:

1. Monarch launches one Modal cluster for the run.
2. A subset of nodes starts Megatron learner processes.
3. A subset of nodes starts SGLang rollout servers.
4. Reward execution runs either in-cluster or via pluggable external calls.
5. Rollout traffic continues while learner state advances.
6. Candidate adapter versions are published and selectively refreshed into rollout nodes.
7. Promotion and rollback happen without tearing down the whole cluster.

## Minimal data contracts

### Episode record

```json
{
  "tenant_id": "t1",
  "run_id": "run_123",
  "adapter_version": "a17",
  "prompt": "...",
  "completion": "...",
  "reward": 0.84,
  "reward_components": {
    "format": 1.0,
    "accuracy": 0.68
  },
  "generation_config_hash": "cfg_abc",
  "trace_id": "trace_xyz"
}
```

### Adapter manifest

```json
{
  "tenant_id": "t1",
  "adapter_version": "a18",
  "parent_version": "a17",
  "base_model_family": "glm47_flash",
  "base_checkpoint_hash": "sha256:...",
  "backend": "megatron",
  "serving_target": "sglang",
  "lora": {
    "rank": 128,
    "alpha": 32,
    "dropout": 0.05
  }
}
```

These contracts should be stabilized early. Changing them late will be painful because every plane depends on them.
