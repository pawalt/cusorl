from collections.abc import Sequence

from cusorl.learning import SimplePolicyLearner
from cusorl.learning.trajectory import RolloutChoice
from cusorl.monarch.models import RunSpec
from cusorl.monarch.registry import AdapterRegistry
from cusorl.monarch.runner import ExperimentRunner, ExperimentRunnerConfig
from cusorl.platform.modal import NoopModalRuntime
from cusorl.rewards import KeywordReward
from cusorl.schemas import AdapterLifecycleState
from cusorl.storage import ModalArtifactStore


class FixedRolloutBackend:
    """Deterministic rollout that always returns the mapped preferred action."""

    def __init__(self, action: str) -> None:
        self._action = action

    def generate(
        self,
        prompts: Sequence[str],
        adapter_version: str,
        iteration: int,
    ) -> list[RolloutChoice]:
        del iteration
        return [
            RolloutChoice(
                prompt=prompt,
                action=self._action,
                action_index=0,
                probabilities={"good": 0.8, "bad": 0.2},
                adapter_version=adapter_version,
                iteration=0,
                group_id=prompt,
            )
            for prompt in prompts
        ]


def test_experiment_runner_publishes_active_candidate(tmp_path) -> None:
    store = ModalArtifactStore(tmp_path / "workspace")
    registry = AdapterRegistry(store)
    learner = SimplePolicyLearner(action_space=("good", "bad"))
    runner = ExperimentRunner(
        ExperimentRunnerConfig(
            rollout_backend=FixedRolloutBackend("good"),
            reward_function=KeywordReward(
                expectations={"prompt-1": "good", "prompt-2": "good"},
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
            tenant_id="tenant-a",
            project_id="project-b",
            base_model_family="glm47",
            base_checkpoint_hash="sha256:base",
            run_seed=42,
            lora_rank=16,
            lora_alpha=16,
            lora_dropout=0.0,
            prompts=("prompt-1", "prompt-2"),
            episodes_per_iteration=2,
            max_iterations=1,
            learning_rate=0.1,
                promotion_threshold=0.0,
                target_actions=("good", "bad"),
                run_id="run-demo",
            )
        )

    assert result.state.value == "completed"
    assert result.iterations == 1
    assert result.active_adapter_version.endswith("iter001")

    active = registry.get_active("tenant-a", "project-b", "glm47")
    assert active is not None
    assert active.state == AdapterLifecycleState.ACTIVE
