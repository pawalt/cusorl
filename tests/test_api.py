"""Tests for the importable training API."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from cusorl.api import TrainingOptions, _build_spec_from_options, run_training
from cusorl.learning.interfaces import LearnerProtocol
from cusorl.learning.trajectory import RolloutChoice
from cusorl.monarch.models import LearningAlgorithm, RunSpec
from cusorl.monarch.registry import AdapterRegistry
from cusorl.rewards import ConstantReward
from cusorl.storage import ModalArtifactStore


def test_run_training_from_options_works(tmp_path) -> None:
    workspace_root = tmp_path / "run-default"
    options = TrainingOptions(
        tenant_id="tenant-a",
        project_id="project-b",
        base_model_family="glm47",
        base_checkpoint_hash="sha256:api-default",
        run_id="api-simple",
        episodes_per_iteration=2,
        max_iterations=1,
        workspace_root=workspace_root,
    )

    result = run_training(options=options, reward_function=ConstantReward(1.0))
    assert result.state.value == "completed"
    assert result.iterations == 1

    store = ModalArtifactStore(workspace_root)
    registry = AdapterRegistry(store)
    active = registry.get_active("tenant-a", "project-b", "glm47")
    assert active is not None
    assert active.adapter_version == "api-simple-iter001"


class _StaticPolicyBackend:
    """Deterministic rollout backend for run_spec-focused path."""

    def generate(
        self,
        prompts: Sequence[str],
        adapter_version: str,
        iteration: int,
    ) -> list[RolloutChoice]:
        del adapter_version, iteration
        return [
            RolloutChoice(
                prompt=prompt,
                action="yes",
                action_index=0,
                probabilities={"yes": 1.0, "no": 0.0},
                adapter_version="seed",
                iteration=0,
            )
            for prompt in prompts
        ]


class _SimpleLearner(LearnerProtocol):
    """Minimal learner used to validate run_spec-based API execution."""

    STATE_FORMAT = "run_spec_test_v1"

    def __init__(self) -> None:
        self.train_calls = 0

    def set_learning_rate(self, learning_rate: float) -> None:
        del learning_rate

    def set_seed(self, seed: int) -> None:
        del seed

    def train_step(
        self,
        episodes: list,
        algorithm=None,
        metadata=None,
    ) -> dict[str, float]:
        del algorithm, metadata
        self.train_calls += 1
        reward_total = sum(episode.reward for episode in episodes)
        return {
            "mean_reward": reward_total / len(episodes),
            "loss": 0.0,
            "sample_count": len(episodes),
        }

    def serialize_state(
        self,
        *,
        checkpoint_root: Path | None = None,
    ) -> dict[str, object]:
        del checkpoint_root
        return {"format": self.STATE_FORMAT}

    def restore_state(
        self,
        state: dict[str, object],
        *,
        checkpoint_root: Path | None = None,
    ) -> None:
        del state, checkpoint_root


def test_run_training_with_explicit_run_spec_and_components(tmp_path) -> None:
    workspace_root = tmp_path / "run-explicit"
    store = ModalArtifactStore(workspace_root)
    registry = AdapterRegistry(store)
    learner = _SimpleLearner()
    rollout = _StaticPolicyBackend()

    run_spec = RunSpec(
        tenant_id="tenant-a",
        project_id="project-b",
        base_model_family="glm47",
        base_checkpoint_hash="sha256:api-explicit",
        run_id="run-explicit",
        run_seed=11,
        algorithm=LearningAlgorithm.BASIC,
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.05,
        prompts=("prompt-1",),
        target_actions=("yes", "no"),
        episodes_per_iteration=1,
        max_iterations=1,
        learning_rate=1e-4,
        promotion_threshold=0.0,
        metadata={},
    )
    result = run_training(
        run_spec=run_spec,
        learner=learner,
        rollout_backend_impl=rollout,
        reward_function=ConstantReward(1.0),
        artifact_store=store,
        registry=registry,
    )

    assert result.run_id == "run-explicit"
    assert result.iterations == 1
    assert learner.train_calls == 1


def test_run_training_rejects_run_spec_without_dependencies() -> None:
    run_spec = RunSpec(
        tenant_id="tenant",
        project_id="project",
        base_model_family="glm47",
        base_checkpoint_hash="sha256:api-missing",
        run_id="run-missing",
        run_seed=0,
        algorithm=LearningAlgorithm.BASIC,
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.0,
        prompts=("prompt-1",),
        target_actions=("yes", "no"),
        episodes_per_iteration=1,
        max_iterations=1,
        learning_rate=1e-4,
        metadata={},
    )
    # API should force explicit injection when callers pass a pre-built run spec.
    with pytest.raises(ValueError, match="When run_spec is provided"):
        run_training(run_spec=run_spec)


def test_build_spec_uses_hf_model_id_for_checkpoint_hash() -> None:
    options = TrainingOptions(
        tenant_id="tenant-a",
        project_id="project-b",
        base_model_family="qwen2.5",
        backend="hf",
        run_id="hf-checksum",
        hf_model_id="org/research-model",
        episodes_per_iteration=1,
        max_iterations=1,
    )

    spec = _build_spec_from_options(options)

    assert spec.base_checkpoint_hash == "hf:org/research-model"
    assert spec.lora_target_modules == options.hf_lora_target_modules
