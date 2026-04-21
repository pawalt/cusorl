"""Small runnable example that executes a local training slice."""

from __future__ import annotations

import argparse
from pathlib import Path

from cusorl.learning import SimplePolicyLearner
from cusorl.monarch.models import LearningAlgorithm, RunSpec
from cusorl.monarch.registry import AdapterRegistry
from cusorl.monarch.runner import ExperimentRunner, ExperimentRunnerConfig
from cusorl.platform.modal import NoopModalRuntime
from cusorl.rewards import KeywordReward
from cusorl.serving.rollout import ToyRolloutBackend
from cusorl.storage import ModalArtifactStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local cusorl training demo.")
    parser.add_argument("--tenant", default="demo-tenant")
    parser.add_argument("--project", default="demo-project")
    parser.add_argument(
        "--base-model",
        default="glm47",
    )
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument(
        "--algorithm",
        choices=[algorithm.value for algorithm in LearningAlgorithm],
        default=LearningAlgorithm.GRPO.value,
    )
    parser.add_argument(
        "--workspace-root",
        default="/tmp/cusorl",
        help="Local workspace for manifests, checkpoints, and run metadata.",
    )
    parser.add_argument("--algorithm-group-size", type=int, default=1)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from checkpoint if it exists for this run id.",
    )
    parser.add_argument("--run-id", default="local-demo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    learner = SimplePolicyLearner(
        action_space=("good", "bad"),
        feature_buckets=16,
        learning_rate=0.2,
        random_seed=33,
    )
    rollout_backend = ToyRolloutBackend(learner=learner)
    store = ModalArtifactStore(Path(args.workspace_root))
    registry = AdapterRegistry(artifact_store=store)
    runner = ExperimentRunner(
        ExperimentRunnerConfig(
            rollout_backend=rollout_backend,
            reward_function=KeywordReward(
                expectations={
                    "prompt-1": "good",
                    "prompt-2": "good",
                    "prompt-3": "bad",
                },
                default=0.0,
            ),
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
            lora_rank=16,
            lora_alpha=16,
            lora_dropout=0.0,
            prompts=("prompt-1", "prompt-2", "prompt-3"),
            episodes_per_iteration=args.batch_size,
            max_iterations=args.iterations,
            algorithm=LearningAlgorithm(args.algorithm),
            algorithm_group_size=args.algorithm_group_size,
            learning_rate=0.2,
            promotion_threshold=0.0,
            target_actions=("good", "bad"),
            resume=args.resume,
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
