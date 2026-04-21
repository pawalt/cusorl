from collections.abc import Sequence
from pathlib import Path

from cusorl.learning import SimplePolicyLearner
from cusorl.learning.trajectory import RolloutChoice
from cusorl.monarch.models import LearningAlgorithm, RunSpec
from cusorl.monarch.registry import AdapterRegistry
from cusorl.monarch.runner import ExperimentRunner, ExperimentRunnerConfig
from cusorl.rewards import KeywordReward
from cusorl.schemas import (
    AdapterArtifact,
    AdapterLifecycleState,
    AdapterManifest,
    LoraConfig,
)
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


class StateFormatAwareLearner:
    """Learner with an explicit checkpoint format to verify runtime checks."""

    STATE_FORMAT = "huggingface_lora_v1"

    def __init__(self) -> None:
        self._restore_calls = 0

    def set_learning_rate(self, learning_rate: float) -> None:
        del learning_rate

    def set_seed(self, seed: int) -> None:
        del seed

    def train_step(
        self,
        episodes: Sequence[RolloutChoice],
        algorithm=None,
        metadata=None,
    ):
        del episodes, algorithm, metadata
        return {
            "mean_reward": 0.0,
            "loss": 0.0,
            "sample_count": 0,
        }

    def serialize_state(
        self,
        *,
        checkpoint_root: None | object = None,
    ) -> dict[str, object]:
        del checkpoint_root
        return {"format": "huggingface_lora_v1"}

    def restore_state(self, state: dict[str, object], *, checkpoint_root=None) -> None:
        del checkpoint_root
        self._restore_calls += 1
        if state.get("format") != "huggingface_lora_v1":
            raise ValueError("state format mismatch")


class BackfillingLearner:
    """Learner that can regenerate a serving adapter directory on demand."""

    STATE_FORMAT = "huggingface_lora_v1"

    def set_learning_rate(self, learning_rate: float) -> None:
        del learning_rate

    def set_seed(self, seed: int) -> None:
        del seed

    def train_step(
        self,
        episodes: Sequence[RolloutChoice],
        algorithm=None,
        metadata=None,
    ):
        del episodes, algorithm, metadata
        return {
            "mean_reward": 0.0,
            "loss": 0.0,
            "sample_count": 0,
        }

    def serialize_state(
        self,
        *,
        checkpoint_root: None | Path = None,
    ) -> dict[str, object]:
        if checkpoint_root is not None:
            (checkpoint_root / "adapter_peft").mkdir(parents=True, exist_ok=True)
        return {
            "format": "huggingface_lora_v1",
            "checkpoint_files": {"serving_adapter_dir": "adapter_peft"},
        }

    def restore_state(self, state: dict[str, object], *, checkpoint_root=None) -> None:
        del checkpoint_root
        if state.get("format") != "huggingface_lora_v1":
            raise ValueError("state format mismatch")


class RecordingModalRuntime:
    """Runtime stub capturing serving and metric side effects."""

    def __init__(self) -> None:
        self.refresh_calls: list[str] = []
        self.metrics_calls: list[dict[str, object]] = []

    def refresh_adapter(self, manifest) -> None:
        self.refresh_calls.append(manifest.adapter_version)

    def publish_metrics(self, run_id: str, metrics: dict[str, object]) -> None:
        self.metrics_calls.append({"run_id": run_id, "metric": metrics})


class LegacyServingRuntime:
    """Runtime stub that requires a PEFT serving directory to exist."""

    def __init__(self, store: ModalArtifactStore) -> None:
        self._store = store
        self.refresh_calls: list[str] = []

    def refresh_adapter(self, manifest) -> None:
        self.refresh_calls.append(manifest.adapter_version)
        adapter_root = (
            self._store.adapter_root_path(
                manifest.tenant_id,
                manifest.project_id,
                manifest.base_model_family,
                manifest.adapter_version,
            )
            / "adapter_peft"
        )
        if not adapter_root.exists():
            raise RuntimeError(
                f"missing PEFT adapter directory for {manifest.adapter_version}"
            )

    def publish_metrics(self, run_id: str, metrics: dict[str, object]) -> None:
        del run_id, metrics


def build_manifest(
    tenant_id: str,
    project_id: str,
    base_model_family: str,
    adapter_version: str,
    state: AdapterLifecycleState,
    *,
    training_run_id: str = "seeded",
) -> AdapterManifest:
    return AdapterManifest(
        tenant_id=tenant_id,
        project_id=project_id,
        adapter_version=adapter_version,
        parent_version=None,
        base_model_family=base_model_family,
        base_checkpoint_hash="sha256:base",
        state=state,
        backend="megatron",
        serving_target="sglang",
        artifact=AdapterArtifact(
            volume_name="rl-artifacts",
            volume_path="/".join(
                [
                    "tenants",
                    tenant_id,
                    "projects",
                    project_id,
                    "base-models",
                    base_model_family,
                    "adapters",
                    adapter_version,
                ]
            ),
            manifest_id=adapter_version,
        ),
        lora=LoraConfig(
            rank=16,
            alpha=16,
            dropout=0.0,
            target_modules=("qkv",),
        ),
        training_run_id=training_run_id,
    )


def _base_run_spec(
    run_id: str,
    max_iterations: int,
) -> RunSpec:
    return RunSpec(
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
        max_iterations=max_iterations,
        learning_rate=0.1,
        promotion_threshold=0.0,
        target_actions=("good", "bad"),
        run_id=run_id,
    )


def _build_test_runner(
    tmp_path: Path,
) -> tuple[
    ModalArtifactStore,
    AdapterRegistry,
    SimplePolicyLearner,
    RecordingModalRuntime,
    ExperimentRunner,
]:
    store = ModalArtifactStore(tmp_path / "workspace")
    registry = AdapterRegistry(store)
    learner = SimplePolicyLearner(action_space=("good", "bad"))
    runtime = RecordingModalRuntime()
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
            modal_runtime=runtime,
        )
    )
    return store, registry, learner, runtime, runner


def test_experiment_runner_publishes_active_candidate(tmp_path) -> None:
    store, registry, _learner, runtime, runner = _build_test_runner(tmp_path)

    result = runner.run(_base_run_spec("run-demo", max_iterations=1))

    assert result.state.value == "completed"
    assert result.iterations == 1
    assert result.active_adapter_version.endswith("iter001")

    active = registry.get_active("tenant-a", "project-b", "glm47")
    assert active is not None
    assert active.state == AdapterLifecycleState.ACTIVE
    assert runtime.refresh_calls
    assert runtime.metrics_calls

    checkpoint = store.read_run_checkpoint(
        tenant_id="tenant-a",
        project_id="project-b",
        run_id="run-demo",
    )
    assert checkpoint is not None
    assert checkpoint.iterations_completed == 1


def test_existing_active_is_archived_when_promoted(tmp_path) -> None:
    store, registry, learner, runtime, runner = _build_test_runner(tmp_path)

    existing_manifest = build_manifest(
        tenant_id="tenant-a",
        project_id="project-b",
        base_model_family="glm47",
        adapter_version="existing-active",
        state=AdapterLifecycleState.ACTIVE,
    )
    registry.register(existing_manifest)
    runner.run(_base_run_spec("run-demo", max_iterations=1))

    active = registry.get_active("tenant-a", "project-b", "glm47")
    assert active is not None
    assert active.adapter_version == "run-demo-iter001"
    assert runtime.refresh_calls == ["run-demo-seed", "run-demo-iter001"]

    archived = [
        manifest
        for manifest in registry.list_adapters("tenant-a", "project-b", "glm47")
        if manifest.adapter_version == "existing-active"
    ]
    assert len(archived) == 1
    assert archived[0].state == AdapterLifecycleState.ARCHIVED


def test_existing_active_is_reloaded_before_new_iterations(tmp_path) -> None:
    store, registry, learner, runtime, runner = _build_test_runner(tmp_path)

    existing_manifest = build_manifest(
        tenant_id="tenant-a",
        project_id="project-b",
        base_model_family="glm47",
        adapter_version="existing-active",
        state=AdapterLifecycleState.ACTIVE,
    )
    registry.register(existing_manifest)
    store.write_weights(
        existing_manifest,
        learner.serialize_state(checkpoint_root=None),
    )

    runner.run(_base_run_spec("run-demo", max_iterations=1))

    assert runtime.refresh_calls == ["existing-active", "run-demo-iter001"]


def test_legacy_active_backfills_serving_adapter_before_reload(tmp_path) -> None:
    store = ModalArtifactStore(tmp_path / "workspace")
    registry = AdapterRegistry(store)
    learner = BackfillingLearner()
    runtime = LegacyServingRuntime(store)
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
            modal_runtime=runtime,
        )
    )

    existing_manifest = build_manifest(
        tenant_id="tenant-a",
        project_id="project-b",
        base_model_family="glm47",
        adapter_version="legacy-active",
        state=AdapterLifecycleState.ACTIVE,
    )
    registry.register(existing_manifest)
    store.write_weights(
        existing_manifest,
        learner.serialize_state(checkpoint_root=None),
    )

    runner.run(_base_run_spec("run-demo", max_iterations=1))

    assert runtime.refresh_calls[:2] == ["legacy-active", "legacy-active"]
    assert (
        store.adapter_root_path(
            "tenant-a",
            "project-b",
            "glm47",
            "legacy-active",
        )
        / "adapter_peft"
    ).exists()


def test_isolated_tenants_keep_separate_runs_and_artifacts(tmp_path) -> None:
    store, registry, learner, runtime, runner = _build_test_runner(tmp_path)

    tenant_a_run = _base_run_spec("tenant-a-run", max_iterations=1).model_copy(
        update={"tenant_id": "tenant-a", "project_id": "project-1"}
    )
    tenant_b_run = _base_run_spec("tenant-b-run", max_iterations=1).model_copy(
        update={"tenant_id": "tenant-b", "project_id": "project-1"}
    )

    result_a = runner.run(tenant_a_run)
    result_b = runner.run(tenant_b_run)

    assert result_a.iterations == 1
    assert result_b.iterations == 1
    assert result_a.active_adapter_version != result_b.active_adapter_version

    assert (
        store.run_checkpoint_path("tenant-a", "project-1", "tenant-a-run")
        != store.run_checkpoint_path("tenant-b", "project-1", "tenant-b-run")
    )


def test_experiment_runner_resumes_from_checkpoint(tmp_path) -> None:
    store, registry, learner, runtime, runner = _build_test_runner(tmp_path)
    spec = _base_run_spec("run-resume", max_iterations=1)
    first = runner.run(spec)

    assert first.iterations == 1
    assert first.active_adapter_version == "run-resume-iter001"
    runtime.refresh_calls.clear()
    runtime.metrics_calls.clear()

    resumed = runner.run(spec.model_copy(update={"max_iterations": 3}))
    assert resumed.iterations == 2
    assert resumed.active_adapter_version == "run-resume-iter003"
    assert runtime.refresh_calls

    checkpoint = store.read_run_checkpoint(
        tenant_id="tenant-a",
        project_id="project-b",
        run_id="run-resume",
    )
    assert checkpoint is not None
    assert checkpoint.iterations_completed == 3
    assert checkpoint.next_iteration == 4


def test_experiment_runner_reports_state_format_mismatch(tmp_path) -> None:
    store, registry, _, runtime, simple_runner = _build_test_runner(tmp_path)
    mismatch_runner = ExperimentRunner(
        ExperimentRunnerConfig(
            rollout_backend=FixedRolloutBackend("good"),
            reward_function=KeywordReward(
                expectations={"prompt-1": "good", "prompt-2": "good"},
                default=0.0,
            ),
            learner=StateFormatAwareLearner(),
            registry=registry,
            artifact_store=store,
            modal_runtime=runtime,
        )
    )

    spec = _base_run_spec("run-format-mismatch", 1)
    simple_runner.run(spec)
    try:
        mismatch_runner.run(spec)
    except ValueError as error:
        assert "incompatible" in str(error)
    else:
        raise AssertionError("Expected learner-format mismatch to fail resume.")


def test_experiment_runner_falls_back_to_seed_on_format_mismatch(tmp_path) -> None:
    store, registry, _, runtime, runner = _build_test_runner(tmp_path)
    run_learner = StateFormatAwareLearner()
    # runner variable above uses SimplePolicyLearner and is not used for this case.
    # Build a dedicated runner bound to the format-aware learner.
    mismatch_runner = ExperimentRunner(
        ExperimentRunnerConfig(
            rollout_backend=FixedRolloutBackend("good"),
            reward_function=KeywordReward(
                expectations={"prompt-1": "good", "prompt-2": "good"},
                default=0.0,
            ),
            learner=run_learner,
            registry=registry,
            artifact_store=store,
            modal_runtime=runtime,
        )
    )

    base_manifest = build_manifest(
        tenant_id="tenant-a",
        project_id="project-b",
        base_model_family="glm47",
        adapter_version="legacy-active",
        state=AdapterLifecycleState.ACTIVE,
    )
    registry.register(base_manifest)
    store.write_weights(
        base_manifest,
        SimplePolicyLearner(action_space=("good", "bad")).serialize_state(
            checkpoint_root=None,
        ),
    )

    result = mismatch_runner.run(_base_run_spec("run-format-fallback", 1))

    assert result.iterations == 1
    assert result.active_adapter_version == "run-format-fallback-iter001"

    active = registry.get_active("tenant-a", "project-b", "glm47")
    assert active is not None
    assert active.adapter_version == "run-format-fallback-iter001"


def test_experiment_runner_rejects_resume_mismatch(tmp_path) -> None:
    store, registry, learner, runtime, runner = _build_test_runner(tmp_path)
    spec = _base_run_spec("run-mismatch", max_iterations=1)
    runner.run(spec)

    mismatched_spec = spec.model_copy(
        update={
            "lora_rank": 8,
        }
    )
    try:
        runner.run(mismatched_spec)
    except ValueError as error:
        assert "LoRA rank mismatch" in str(error)
    else:
        raise AssertionError("Expected resume configuration mismatch to fail")


def test_experiment_runner_rejects_resume_algorithm_mismatch(tmp_path) -> None:
    store, registry, learner, runtime, runner = _build_test_runner(tmp_path)
    spec = _base_run_spec("run-algo", max_iterations=1)
    runner.run(spec)
    try:
        runner.run(spec.model_copy(update={"algorithm": LearningAlgorithm.GSPO}))
    except ValueError as error:
        assert "algorithm mismatch" in str(error)
    else:
        raise AssertionError("Expected resume algorithm mismatch to fail")


def test_experiment_runner_rejects_resume_seed_mismatch(tmp_path) -> None:
    store, registry, learner, runtime, runner = _build_test_runner(tmp_path)
    spec = _base_run_spec("run-seed", max_iterations=1)
    runner.run(spec)
    try:
        runner.run(spec.model_copy(update={"run_seed": 999}))
    except ValueError as error:
        assert "seed mismatch" in str(error)
    else:
        raise AssertionError("Expected resume run seed mismatch to fail")
