"""Core package for the cusorl framework scaffold."""

from cusorl.api import TrainingOptions, build_run_spec, run_training
from cusorl.gsm8k import (
    build_gsm8k_task_bundle,
    format_gsm8k_prompt,
    parse_gsm8k_reference,
)
from cusorl.launcher import (
    DEFAULT_QWEN_MODEL_ID,
    TrainingLaunchPlan,
    run_training_plan,
)
from cusorl.monarch.models import RunCheckpoint, RunResult, RunSpec, RunState
from cusorl.rewards import (
    ConstantReward,
    KeywordReward,
    NumericAnswerReward,
    RewardFunction,
)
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
    "ConstantReward",
    "KeywordReward",
    "NumericAnswerReward",
    "RewardFunction",
    "TrainingLaunchPlan",
    "DEFAULT_QWEN_MODEL_ID",
    "run_training_plan",
    "RunResult",
    "RunCheckpoint",
    "RunSpec",
    "RunState",
    "TrainingOptions",
    "build_run_spec",
    "build_gsm8k_task_bundle",
    "format_gsm8k_prompt",
    "parse_gsm8k_reference",
    "run_training",
]

__version__ = "0.1.0"
