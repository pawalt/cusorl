# Design Signals From The Local Repos

## Why these docs start from Monarch + Megatron + SGLang

The architecture choice is not arbitrary. It falls directly out of the two local repos.

## Signals from `~/projects/monarchlearning`

### Signal 1: the repo is explicitly aimed at a future LoRA RL framework

The README says the end goal is to build intuition so you can later design "a multitenant LoRA RL training framework with Monarch as the orchestrator."

That is not a vague implication. It is the design target.

### Signal 2: the tutorials map RL roles onto Monarch actors

The training-role tutorial separates:

- policy
- reward
- trajectory store
- learner

That strongly suggests Monarch is intended to be the control model for RL subsystems, not the learner backend itself.

### Signal 3: the cluster tutorial separates coordination from physical placement

The cluster tutorials show:

- Modal clustered containers provide ranks and placement
- Monarch builds a global mesh on top
- rank 0 acts as coordinator

That is exactly the control-plane versus execution-plane split used in these docs.

### Signal 4: the roadmap tutorial already names the future subsystems

The roadmap names:

- tenant router
- policy mesh
- reward mesh
- replay buffer
- learner mesh
- checkpoint storage

Those are the seed components of the proposed framework.

## Signals from `~/projects/multinode-training-guide`

### Signal 1: Megatron is already the LoRA learner path

The `megatron` example already demonstrates:

- multi-node Modal cluster launch
- `torchrun`
- Megatron checkpoint conversion
- LoRA training

That makes Megatron-LM the most credible learner backend for the first version.

### Signal 2: RL examples already separate trainer and rollout infrastructure

The `ms-swift-glm5-grpo` example explicitly uses:

- trainer-only topology probing
- separate rollout server nodes
- server-mode rollout instead of colocated inference

This strongly suggests the long-term system should not force learner workers to also be the serving stack.

### Signal 3: `slime` already treats SGLang as a configurable rollout server layer

The `slime` configs include many SGLang-specific serving controls:

- memory fraction
- data-parallel attention
- expert parallel settings
- request concurrency
- speculative decoding

That means the serving layer is already being treated as a first-class subsystem, not a minor helper process.

### Signal 4: Modal is already being used as the common substrate

Across the examples, Modal provides:

- images
- volumes
- secrets
- clustered containers
- RDMA/EFA-enabled launch

That makes it the obvious substrate under both Monarch orchestration and Megatron/SGLang execution.

## Conclusion

The local repos point to a specific design, not just "some RL system":

- Monarch should own orchestration and stateful roles
- Megatron-LM should own learner execution
- SGLang should own rollout serving
- Modal should own placement and infrastructure

The rest of this doc set turns that directional signal into a build plan for a multitenant LoRA training product.
