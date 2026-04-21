"""Domain models for run orchestration."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class RunState(StrEnum):
    """High-level run lifecycle states."""

    PLANNED = "planned"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class LearningAlgorithm(StrEnum):
    """Learning algorithms currently targeted by the runner."""

    GRPO = "grpo"
    GSPO = "gspo"
    BASIC = "basic"


class RunSpec(BaseModel):
    """Configuration for a single training run."""

    tenant_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    base_model_family: str = Field(min_length=1)
    base_checkpoint_hash: str = Field(min_length=1)
    run_id: str | None = None
    run_seed: int = 0
    algorithm: LearningAlgorithm = LearningAlgorithm.GRPO
    lora_rank: int = Field(gt=0)
    lora_alpha: int = Field(gt=0)
    lora_dropout: float = Field(ge=0.0, le=1.0)
    prompts: tuple[str, ...] = ("say this", "answer briefly")
    target_actions: tuple[str, ...] = ("A", "B")
    episodes_per_iteration: int = Field(gt=0)
    max_iterations: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    promotion_threshold: float = 0.05
    batch_size: int | None = None
    algorithm_group_size: int = 1
    adapter_version_prefix: str | None = None
    rollout_group_key: str = "prompt"
    lora_target_modules: tuple[str, ...] = ("qkv",)
    resume: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)

    def get_batch_size(self) -> int:
        return self.batch_size or self.episodes_per_iteration


class RunCheckpoint(BaseModel):
    """Persisted state for resumable training runs."""

    schema_version: Literal["run_checkpoint.v1"] = "run_checkpoint.v1"
    run_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    base_model_family: str = Field(min_length=1)
    base_checkpoint_hash: str = Field(min_length=1)
    algorithm: LearningAlgorithm
    run_seed: int
    lora_rank: int = Field(gt=0)
    lora_alpha: int = Field(gt=0)
    lora_dropout: float = Field(ge=0.0, le=1.0)
    iterations_target: int = Field(gt=0)
    iterations_completed: int = Field(ge=0)
    next_iteration: int = Field(gt=0)
    active_adapter_version: str = Field(min_length=1)
    best_reward: float
    state: RunState = RunState.RUNNING
    state_version: int = 1
    created_at: str | None = None
    updated_at: str | None = None


class RunIterationMetric(BaseModel):
    iteration: int
    mean_reward: float
    loss: float
    adapter_version: str
    sample_count: int
    promoted: bool


class RunResult(BaseModel):
    run_id: str
    state: RunState
    iterations: int
    active_adapter_version: str
    metrics: list[RunIterationMetric]
