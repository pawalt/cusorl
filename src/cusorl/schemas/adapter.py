"""Adapter manifest schema for artifacts stored on Modal volumes."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AdapterLifecycleState(StrEnum):
    """Lifecycle states used by the adapter registry."""

    DRAFT = "draft"
    TRAINING = "training"
    CANDIDATE = "candidate"
    SHADOW = "shadow"
    ACTIVE = "active"
    ROLLBACK = "rollback"
    ARCHIVED = "archived"


class LoraConfig(BaseModel):
    """LoRA hyperparameters required by training and serving."""

    rank: int = Field(gt=0)
    alpha: int = Field(gt=0)
    dropout: float = Field(ge=0.0, le=1.0)
    target_modules: tuple[str, ...] = ()

    model_config = ConfigDict(frozen=True)


class AdapterArtifact(BaseModel):
    """Artifact location metadata backed by a Modal volume path."""

    volume_name: str = Field(min_length=1)
    volume_path: str = Field(min_length=1)
    manifest_id: str = Field(min_length=1)

    model_config = ConfigDict(frozen=True)


class AdapterManifest(BaseModel):
    """Versioned manifest for LoRA adapters produced by learner jobs."""

    schema_version: Literal["adapter_manifest.v1"] = "adapter_manifest.v1"
    tenant_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    adapter_version: str = Field(min_length=1)
    parent_version: str | None = None
    base_model_family: str = Field(min_length=1)
    base_checkpoint_hash: str = Field(min_length=1)
    state: AdapterLifecycleState
    backend: str = Field(min_length=1)
    serving_target: str = Field(min_length=1)
    artifact: AdapterArtifact
    lora: LoraConfig
    training_run_id: str | None = None
    created_at: str | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)
