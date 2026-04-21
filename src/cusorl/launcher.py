"""Host-side launch helpers for Monarch-based training workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from cusorl.api import TrainingOptions, run_training
from cusorl.learning.interfaces import LearnerProtocol
from cusorl.monarch.models import LearningAlgorithm, RunResult
from cusorl.monarch.registry import AdapterRegistry
from cusorl.platform.runtime import ExecutionRuntime
from cusorl.rewards import RewardFunction
from cusorl.serving import RolloutBackend
from cusorl.storage import ModalArtifactStore

DEFAULT_QWEN_MODEL_ID = "Qwen/Qwen2.5-0.5B"


def _coerce_str_sequence(
    value: Sequence[str] | None,
    *,
    field_name: str,
) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        raise ValueError(
            f"{field_name} must be an array of strings, not a single string."
        )
    return tuple(str(item) for item in value)


def _run_plan_fields() -> set[str]:
    return {descriptor.name for descriptor in fields(TrainingLaunchPlan)}


@dataclass(frozen=True)
class TrainingLaunchPlan:
    """Stable, serializable training launch description."""

    tenant_id: str = "demo-tenant"
    project_id: str = "demo-project"
    base_model_family: str = "qwen2_5_0_5b"
    base_checkpoint_hash: str = "sha256:qwen2.5-0.5b"
    run_id: str = "qwen2.5-0.5b-demo"
    run_seed: int = 1
    algorithm: str = LearningAlgorithm.GRPO.value
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    episodes_per_iteration: int = 2
    max_iterations: int = 2
    learning_rate: float = 2e-4
    promotion_threshold: float = 0.0
    batch_size: int | None = None
    algorithm_group_size: int = 1
    adapter_version_prefix: str | None = None
    rollout_group_key: str = "prompt"
    resume: bool = True
    workspace_root: str | Path = "/tmp/cusorl"
    metadata: Mapping[str, Any] | None = None
    backend: str = "hf"
    rollout_backend: str | None = None
    hf_model_id: str = DEFAULT_QWEN_MODEL_ID
    hf_device: str = "cpu"
    hf_max_sequence_length: int = 64
    hf_generation_max_new_tokens: int = 16
    hf_generation_temperature: float = 0.7
    hf_generation_top_p: float = 0.95
    hf_generation_batch_size: int = 2
    hf_lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "down_proj",
        "up_proj",
        "gate_proj",
    )
    rollout_sglang_endpoint: str | None = None
    prompts: tuple[str, ...] | None = None
    target_actions: tuple[str, ...] | None = None

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> TrainingLaunchPlan:
        """Build a validated launch plan from a mapping payload."""
        valid_fields = _run_plan_fields()
        normalized: dict[str, Any] = {
            key: value for key, value in payload.items() if key in valid_fields
        }

        if "hf_lora_target_modules" in normalized:
            normalized["hf_lora_target_modules"] = _coerce_str_sequence(
                normalized.get("hf_lora_target_modules"),
                field_name="hf_lora_target_modules",
            )
        if "prompts" in normalized:
            normalized["prompts"] = _coerce_str_sequence(
                normalized.get("prompts"),
                field_name="prompts",
            )
        if "target_actions" in normalized:
            normalized["target_actions"] = _coerce_str_sequence(
                normalized.get("target_actions"),
                field_name="target_actions",
            )

        return cls(**normalized)

    def to_training_options(
        self,
        workspace_root: str | Path | None = None,
    ) -> TrainingOptions:
        """Convert launch metadata to the core API option model."""
        resolved_workspace = (
            Path(workspace_root)
            if workspace_root is not None
            else Path(self.workspace_root)
        )
        return TrainingOptions(
            tenant_id=self.tenant_id,
            project_id=self.project_id,
            base_model_family=self.base_model_family,
            base_checkpoint_hash=self.base_checkpoint_hash,
            run_id=self.run_id,
            run_seed=self.run_seed,
            algorithm=self.algorithm,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            episodes_per_iteration=self.episodes_per_iteration,
            max_iterations=self.max_iterations,
            learning_rate=self.learning_rate,
            promotion_threshold=self.promotion_threshold,
            batch_size=self.batch_size,
            algorithm_group_size=self.algorithm_group_size,
            adapter_version_prefix=self.adapter_version_prefix,
            rollout_group_key=self.rollout_group_key,
            resume=self.resume,
            workspace_root=resolved_workspace,
            metadata=self.metadata,
            backend=self.backend,
            rollout_backend=self.rollout_backend,
            hf_model_id=self.hf_model_id,
            hf_device=self.hf_device,
            hf_max_sequence_length=self.hf_max_sequence_length,
            hf_generation_max_new_tokens=self.hf_generation_max_new_tokens,
            hf_generation_temperature=self.hf_generation_temperature,
            hf_generation_top_p=self.hf_generation_top_p,
            hf_generation_batch_size=self.hf_generation_batch_size,
            hf_lora_target_modules=self.hf_lora_target_modules,
            rollout_sglang_endpoint=self.rollout_sglang_endpoint,
            prompts=self.prompts,
            target_actions=self.target_actions,
        )

    def to_payload(self) -> dict[str, Any]:
        """Serialize to a transport-friendly mapping."""
        payload = self.__dict__.copy()
        payload["workspace_root"] = str(payload["workspace_root"])
        return payload


def run_training_plan(
    plan: TrainingLaunchPlan | Mapping[str, Any],
    *,
    workspace_root: str | Path | None = None,
    learner: LearnerProtocol | None = None,
    rollout_backend_impl: RolloutBackend | None = None,
    reward_function: RewardFunction | None = None,
    artifact_store: ModalArtifactStore | None = None,
    registry: AdapterRegistry | None = None,
    modal_runtime: ExecutionRuntime | None = None,
) -> RunResult:
    """Launch a training run from a typed request or raw payload.

    This is intentionally thin so host code can inject its own components while
    keeping the runner contract stable.
    """
    resolved_plan = (
        plan
        if isinstance(plan, TrainingLaunchPlan)
        else TrainingLaunchPlan.from_mapping(plan)
    )

    training_options = resolved_plan.to_training_options(workspace_root=workspace_root)
    return run_training(
        options=training_options,
        learner=learner,
        rollout_backend_impl=rollout_backend_impl,
        reward_function=reward_function,
        artifact_store=artifact_store,
        registry=registry,
        modal_runtime=modal_runtime,
    )
