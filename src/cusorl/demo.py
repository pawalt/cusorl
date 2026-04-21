"""Small runnable example that executes a local training slice."""

from __future__ import annotations

import argparse
from pathlib import Path

from cusorl.api import TrainingOptions, run_training
from cusorl.monarch.models import LearningAlgorithm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local cusorl training demo.")
    parser.add_argument("--tenant", default="demo-tenant")
    parser.add_argument("--project", default="demo-project")
    parser.add_argument(
        "--base-model",
        default="glm47",
        help="Logical base model family for the manifest.",
    )
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument(
        "--algorithm",
        choices=[algorithm.value for algorithm in LearningAlgorithm],
        default=LearningAlgorithm.GRPO.value,
    )
    parser.add_argument(
        "--algorithm-group-size",
        type=int,
        default=1,
        help="How many rollouts to run per prompt for grouped update algorithms.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
    )
    parser.add_argument(
        "--workspace-root",
        default="/tmp/cusorl",
        help="Local workspace for manifests, checkpoints, and run metadata.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from checkpoint if it exists for this run id.",
    )
    parser.add_argument("--run-id", default="local-demo")
    parser.add_argument(
        "--backend",
        choices=["simple", "hf"],
        default="simple",
        help="Policy backend used by learner and rollout.",
    )
    parser.add_argument(
        "--hf-model-id",
        default="hf-internal-testing/tiny-random-Qwen2ForCausalLM",
    )
    parser.add_argument(
        "--hf-device",
        default="auto",
        help="torch device string, e.g. cpu, cuda, auto.",
    )
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        nargs="*",
        default=("qkv", "o_proj", "down_proj", "up_proj", "gate_proj"),
    )
    parser.add_argument(
        "--rollout-backend",
        choices=["local", "sglang"],
        default="sglang",
        help="Use local rollout via learner.generate() or external SGLang endpoint.",
    )
    parser.add_argument(
        "--sglang-endpoint",
        default=None,
        help="HTTP endpoint for SGLang completion service.",
    )
    parser.add_argument("--max-sequence-length", type=int, default=64)
    parser.add_argument("--generation-max-new-tokens", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    options = TrainingOptions(
        tenant_id=args.tenant,
        project_id=args.project,
        base_model_family=args.base_model,
        base_checkpoint_hash="sha256:demo",
        run_id=args.run_id,
        run_seed=1,
        algorithm=args.algorithm,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        episodes_per_iteration=args.batch_size,
        max_iterations=args.iterations,
        learning_rate=args.learning_rate,
        promotion_threshold=0.0,
        batch_size=args.batch_size,
        algorithm_group_size=args.algorithm_group_size,
        resume=args.resume,
        workspace_root=Path(args.workspace_root),
        backend=args.backend,
        rollout_backend=args.rollout_backend,
        hf_model_id=args.hf_model_id,
        hf_device=args.hf_device,
        hf_max_sequence_length=args.max_sequence_length,
        hf_generation_max_new_tokens=args.generation_max_new_tokens,
        hf_lora_target_modules=args.lora_target_modules,
        rollout_sglang_endpoint=args.sglang_endpoint,
        metadata={"backend": args.backend},
    )
    result = run_training(options=options)

    print(f"run_id={result.run_id}")
    print(f"active_adapter={result.active_adapter_version}")
    print(f"iterations={result.iterations}")
    if result.metrics:
        print(f"final_reward={result.metrics[-1].mean_reward:.4f}")
    else:
        print("final_reward=not_run")


if __name__ == "__main__":
    main()
