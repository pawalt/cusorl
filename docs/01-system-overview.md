# System Overview

## Objective

Build a reinforcement learning framework that is optimized for training and serving LoRA adapters on shared base models. The framework should support:

- single-tenant development and debugging
- multi-node RL training
- fast rollout generation
- adapter versioning and promotion
- future multitenant scheduling and isolation

The architectural choice is:

- Monarch for orchestration and stateful role modeling
- Megatron-LM for training and optimizer-heavy learner execution
- SGLang for high-throughput generation
- Modal for images, volumes, clusters, and GPU placement

## Why this split is the right one

### Monarch

Monarch is the right control-plane abstraction because the system naturally decomposes into long-lived roles:

- tenant router
- experiment controller
- policy rollout coordinator
- reward coordinator
- learner coordinator
- adapter registry
- checkpoint publisher
- scheduler

These are stateful services with explicit endpoints, which matches Monarch's actor model directly.

### Megatron-LM

Megatron-LM is the right learner backend because the training side needs:

- LoRA-aware fine-tuning on large models
- tensor, pipeline, expert, and data parallelism
- multi-node torchrun execution
- efficient checkpointing and resume behavior

The local `multinode-training-guide/megatron` example already shows the core pattern: Modal cluster allocation, `torchrun`, Megatron checkpoint handling, and LoRA-specific training settings.

### SGLang

SGLang should be the inference plane because the rollout side needs:

- high-throughput decoding
- request batching
- low-latency adapter-aware serving
- a clean operational boundary from the learner process group, even when both live inside the same Modal cluster

The `slime` configs and the `ms-swift-glm5-grpo` example both point in this direction: RL systems want a distinct rollout server tier rather than forcing training workers to also own generation.

## System goal in one sentence

Use Monarch to manage tenant-scoped RL workflows inside a single Modal cluster, assign some nodes to Megatron learner work and others to SGLang rollout serving, and keep tenant adapters moving safely between training and serving.

## Top-level architecture

```text
                 +-------------------------+
                 |   Product/API Layer     |
                 | jobs, tenants, auth     |
                 +------------+------------+
                              |
                              v
                 +-------------------------+
                 | Monarch Control Plane   |
                 | actors and meshes       |
                 +------------+------------+
                              |
                              v
      +--------------------------------------------------+
      | Modal Cluster For One RL Run                     |
      | rank/host topology + RDMA fabric                 |
      |                                                  |
      |  +----------------+    +----------------------+  |
      |  | Rollout Nodes  |    | Learner Nodes        |  |
      |  | SGLang pools   |    | Megatron processes   |  |
      |  +--------+-------+    +-----------+----------+  |
      |           |                            |         |
      |           +-------------+--------------+         |
      |                         |                        |
      |                +--------v--------+               |
      |                | Reward / Eval   |               |
      |                | local or remote |               |
      |                +-----------------+               |
      +--------------------------------------------------+
                              |
                              v
                 +-------------------------+
                 | Shared State Plane      |
                 | queues, episodes,       |
                 | adapter registry,       |
                 | checkpoints, metrics    |
                 +-------------------------+
```

## Primary design principle

Keep the control plane and the GPU data plane separate.

Monarch should decide what runs, where it runs, what version of an adapter is current, and how a tenant consumes shared capacity. It should not become the place where token generation or gradient updates happen directly.

At the same time, the default deployment assumption should be one Modal cluster per active RL run, with explicit training-node and rollout-node partitions inside that cluster. The separation is logical and operational, not necessarily separate-job-by-default.

## Core assumptions

- Base models are large enough that full per-tenant copies are unacceptable.
- The product direction is adapter-first, not full-model-fine-tune-first.
- Training and serving must share a common adapter artifact format and lifecycle.
- The primary RL execution mode should support asynchronous training, where rollout serving can continue while learner state advances.
- The first usable product should support one base model family well before supporting many.
- Tenant isolation matters at queue, artifact, and scheduler boundaries even if GPUs are physically shared.

## Non-goals for the first version

- full generality across every RL algorithm
- arbitrary training backends
- multi-base-model scheduling from day one
- hard real-time adapter migration between every serving replica

The first architecture should optimize for one strong path:

- GRPO/PPO-style RL loops
- one or two model families
- LoRA and possibly QLoRA adapters
- clean upgrade path to multitenancy
