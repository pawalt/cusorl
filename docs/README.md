# RL Framework Architecture Docs

This doc set turns the ideas in `~/projects/monarchlearning` and `~/projects/multinode-training-guide` into a concrete architecture plan for a LoRA-first RL framework with:

- Monarch as the orchestrator
- Megatron-LM as the learner backend
- SGLang as the inference server
- Modal as the execution substrate

## Reading order

1. [00-design-signals.md](./00-design-signals.md)
2. [01-system-overview.md](./01-system-overview.md)
3. [02-control-and-data-plane.md](./02-control-and-data-plane.md)
4. [03-lora-multitenancy.md](./03-lora-multitenancy.md)
5. [04-runtime-flows.md](./04-runtime-flows.md)
6. [05-roadmap.md](./05-roadmap.md)
7. [06-version-control-and-dev-workflow.md](./06-version-control-and-dev-workflow.md)
8. [07-local-training-implementation.md](./07-local-training-implementation.md)
9. [08-runtime-contracts.md](./08-runtime-contracts.md)
10. [09-hf-megatron-sglang-implementation.md](./09-hf-megatron-sglang-implementation.md)
11. [10-dedicated-deployment-adapter.md](./10-dedicated-deployment-adapter.md)
12. [11-modal-run-example.md](./11-modal-run-example.md)
13. [12-gsm8k-runbook.md](./12-gsm8k-runbook.md)

## Design inputs from the local repos

- `monarchlearning` contributes the actor model, actor meshes, cluster mental model, and the explicit mapping of policy, reward, replay, and learner roles.
- `multinode-training-guide` contributes the practical Modal patterns for multi-node clusters, LoRA training with Megatron, and RL training layouts that already separate trainer and rollout infrastructure.

## Intended outcome

The goal is not a generic RL library. The goal is a production-oriented framework that can evolve into a multitenant LoRA training product where many tenants share base models and GPU pools while keeping adapters, queues, checkpoints, and policies isolated.
