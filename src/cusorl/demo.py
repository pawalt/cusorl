"""Small runnable example that executes a local training slice."""

from __future__ import annotations

import argparse
from pathlib import Path

from cusorl.learning import HuggingFacePolicyLearner, SimplePolicyLearner
from cusorl.monarch.models import LearningAlgorithm, RunSpec
from cusorl.monarch.registry import AdapterRegistry
from cusorl.monarch.runner import ExperimentRunner, ExperimentRunnerConfig
from cusorl.platform.modal import NoopModalRuntime
from cusorl.rewards import KeywordReward, RewardFunction
from cusorl.serving import (
    LocalPolicyRolloutBackend,
    SglangRolloutBackend,
    ToyRolloutBackend,
)
from cusorl.storage import ModalArtifactStore


class TargetWordReward(RewardFunction):
    """Reward callback for simple text alignment prompts."""

    def __init__(self, expected_by_prompt: dict[str, str]) -> None:
        self.expected_by_prompt = expected_by_prompt

    def score(self, prompt: str, action: str, context: dict[str, object]) -> float:
        del context
        expected = self.expected_by_prompt.get(prompt)
        if expected is None:
            return 0.0
        return 1.0 if expected.lower() in action.lower() else 0.0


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
        default="local",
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


def _build_backend(
    args: argparse.Namespace,
    learner,
) -> tuple[
    LocalPolicyRolloutBackend | SglangRolloutBackend | ToyRolloutBackend,
    RewardFunction,
    tuple[str, ...],
]:
    if args.rollout_backend == "sglang":
        if args.backend != "hf":
            raise RuntimeError(
                "--rollout-backend=sglang is only supported with --backend=hf",
            )
        if not args.sglang_endpoint:
            raise RuntimeError(
                "--sglang-endpoint is required when --rollout-backend=sglang",
            )
        return (
            SglangRolloutBackend(
                endpoint_url=args.sglang_endpoint,
                generation_config={"max_tokens": args.generation_max_new_tokens},
            ),
            TargetWordReward(
                expected_by_prompt={
                    "Return only 'yes':": "yes",
                    "Return only 'no':": "no",
                    "Answer with either yes or no.": "yes",
                }
            ),
            ("yes", "no"),
        )

    if args.backend == "hf":
        return (
            LocalPolicyRolloutBackend(learner=learner),
            TargetWordReward(
                expected_by_prompt={
                    "Return only 'yes':": "yes",
                    "Return only 'no':": "no",
                    "Answer with either yes or no.": "yes",
                }
            ),
            ("yes", "no"),
        )

    return (
        ToyRolloutBackend(learner=learner),
        KeywordReward(
            expectations={
                "prompt-1": "good",
                "prompt-2": "good",
                "prompt-3": "bad",
            },
            default=0.0,
        ),
        ("good", "bad"),
    )


def _build_learner(args: argparse.Namespace):
    if args.backend == "hf":
        return HuggingFacePolicyLearner(
            model_id=args.hf_model_id,
            device=args.hf_device,
            random_seed=33,
            learning_rate=args.learning_rate,
            max_sequence_length=args.max_sequence_length,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            lora_target_modules=tuple(args.lora_target_modules),
            generation_max_new_tokens=args.generation_max_new_tokens,
        )

    return SimplePolicyLearner(
        action_space=("good", "bad"),
        feature_buckets=16,
        learning_rate=args.learning_rate,
        random_seed=33,
    )


def main() -> None:
    args = parse_args()
    learner = _build_learner(args)
    rollout_backend, reward_function, target_actions = _build_backend(args, learner)
    run_prompts = (
        "Return only 'yes':",
        "Return only 'no':",
        "Answer with either yes or no.",
    ) if args.backend == "hf" else ("prompt-1", "prompt-2", "prompt-3")

    store = ModalArtifactStore(Path(args.workspace_root))
    registry = AdapterRegistry(artifact_store=store)
    runner = ExperimentRunner(
        ExperimentRunnerConfig(
            rollout_backend=rollout_backend,
            reward_function=reward_function,
            learner=learner,
            registry=registry,
            artifact_store=store,
            modal_runtime=NoopModalRuntime(),
        )
    )

    result = runner.run(
        RunSpec(
            tenant_id=args.tenant,
            project_id=args.project,
            base_model_family=args.base_model,
            base_checkpoint_hash="sha256:demo",
            run_id=args.run_id,
            run_seed=1,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            prompts=run_prompts,
            episodes_per_iteration=args.batch_size,
            max_iterations=args.iterations,
            algorithm=LearningAlgorithm(args.algorithm),
            algorithm_group_size=args.algorithm_group_size,
            learning_rate=args.learning_rate,
            promotion_threshold=0.0,
            target_actions=target_actions,
            resume=args.resume,
            metadata={
                "backend": args.backend,
            },
        )
    )

    print(f"run_id={result.run_id}")
    print(f"active_adapter={result.active_adapter_version}")
    print(f"iterations={result.iterations}")
    if result.metrics:
        print(f"final_reward={result.metrics[-1].mean_reward:.4f}")
    else:
        print("final_reward=not_run")


if __name__ == "__main__":
    main()
