# LoRA And Multitenancy

## Product direction

The future product is not "RL training in general". It is "many tenants training and serving adapters on a shared base-model platform".

That changes the architecture in important ways:

- the base model becomes shared infrastructure
- the adapter becomes the tenant-owned unit of change
- the scheduler optimizes around adapter churn, not only around raw GPU occupancy

## Artifact model

Each tenant should have a namespace:

```text
tenant/
  project/
    base-model-family/
      adapter/
        version/
          manifest.json
          adapter.safetensors
          optimizer/
          tokenizer_overrides/
          metrics.json
          lineage.json
```

## Adapter states

Every adapter version should move through explicit lifecycle states:

- `draft`
- `training`
- `candidate`
- `shadow`
- `active`
- `rollback`
- `archived`

Why this matters:

- learner output should not become instantly live
- serving pools need a promotion contract
- rollback must be a metadata operation before it becomes a retraining operation

## Base model strategy

The architecture should assume a small number of base model families with many tenant adapters on top.

That implies:

- separate SGLang pools per base model family
- separate Megatron learner configs per base model family
- a registry that validates adapter compatibility against base model metadata

An adapter must declare:

- base model family
- base checkpoint hash
- LoRA target modules
- rank, alpha, dropout
- tokenizer compatibility
- training backend compatibility

## Adapter loading model for SGLang

There are two realistic options.

### Option A: load on demand

Pros:

- lower steady-state memory use
- good for long-tail tenants

Cons:

- adapter cold-start latency
- more adapter thrash
- more complex admission control during bursts

### Option B: residency pools

Pros:

- lower latency for hot tenants
- predictable throughput

Cons:

- lower tenant density per GPU pool
- requires eviction policy and popularity tracking

Recommended design:

- support both
- start with residency pools for a small active set and on-demand fallback for the tail

## Adapter refresh model during training

Because the default RL topology assumes one Modal cluster containing both learner nodes and rollout nodes, the system needs an explicit adapter refresh path from Megatron output to SGLang-serving replicas.

That path should support:

- checkpoint-manifest publication through shared storage
- fast in-cluster refresh signaling
- optional high-bandwidth transfer paths when the serving side needs a quick adapter update

The important product constraint is not the exact transport. It is that learner progress must become visible to rollout serving without rebuilding the serving plane from scratch.

## LoRA-aware scheduler requirements

A normal job scheduler is not enough. The scheduler needs to understand:

- which tenants share a base model
- which adapters are already warm in which SGLang pool
- which learner jobs need multi-node exclusivity
- which adapter promotions require serving refresh

The scheduler should optimize for:

- adapter locality
- minimizing reload churn
- fairness across tenants
- bounded training latency

## Isolation boundaries

Multitenancy requires isolation at multiple layers.

### Metadata isolation

- each tenant has separate namespaces, quotas, and ACLs

### Queue isolation

- prompts, trajectories, and training jobs are partitioned by tenant

### Artifact isolation

- checkpoints, adapters, metrics, and reward traces are tenant-scoped

### Serving isolation

- request auth must resolve to an adapter allowlist
- one tenant must not be able to activate another tenant's adapter

### Training isolation

- learner jobs run with tenant-specific manifests and storage prefixes
- optimizer state must never be reused across tenant boundaries unless explicitly cloned

## Training strategy for LoRA-first RL

The learner should update only adapter parameters by default.

Why:

- much lower checkpoint size
- faster publish and rollback
- easier multitenant storage economics
- cleaner serving handoff to SGLang

The learner contract should therefore produce:

- adapter weights
- optimizer state for adapter parameters
- training metadata
- compatibility manifest

Not every run needs to persist full optimizer state forever. The retention policy can keep:

- full state for resumable active runs
- compact state for promoted adapters
- no optimizer state for archived inference-only versions

## Recommended promotion policy

Promotion should be multi-step:

1. learner writes candidate adapter
2. registry validates manifest and lineage
3. shadow serving runs sampled traffic or offline eval
4. scheduler confirms capacity for activation
5. serving plane marks adapter active

This avoids coupling training completion directly to customer-visible serving state.

## Failure modes to design for

- adapter artifact writes succeed but manifest publication fails
- learner publishes a checkpoint incompatible with the serving base model
- SGLang pool accepts traffic before the adapter is fully loaded
- frequent low-volume tenants cause adapter load storms
- one tenant monopolizes learner clusters with long-running jobs

These are product-shaping problems, not implementation details. The doc set should treat them as first-class architecture concerns.
