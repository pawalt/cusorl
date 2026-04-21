"""Core package for the cusorl framework scaffold."""

from cusorl.api import TrainingOptions, build_run_spec, run_training
from cusorl.launcher import (
    DEFAULT_QWEN_MODEL_ID,
    TrainingLaunchPlan,
    run_training_plan,
)
from cusorl.monarch.models import RunCheckpoint, RunResult, RunSpec, RunState
from cusorl.schemas.adapter import (
    AdapterArtifact,
    AdapterLifecycleState,
    AdapterManifest,
    LoraConfig,
)
from cusorl.storage.artifacts import ModalArtifactStore
from cusorl.storage.modal_layout import ModalVolumeLayout

__all__ = [
    "AdapterArtifact",
    "AdapterLifecycleState",
    "AdapterManifest",
    "LoraConfig",
    "ModalArtifactStore",
    "ModalVolumeLayout",
    "TrainingLaunchPlan",
    "DEFAULT_QWEN_MODEL_ID",
    "run_training_plan",
    "RunResult",
    "RunCheckpoint",
    "RunSpec",
    "RunState",
    "TrainingOptions",
    "build_run_spec",
    "run_training",
]

__version__ = "0.1.0"
