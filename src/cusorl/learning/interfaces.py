"""Shared protocol contracts for learner and rollout backends."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from cusorl.learning.trajectory import RolloutEpisode
from cusorl.monarch.models import LearningAlgorithm
from cusorl.serving.rollout import RolloutChoice


class LearnerProtocol(Protocol):
    """Learning backend contract used by the Monarch run loop."""

    def set_learning_rate(self, learning_rate: float) -> None:
        """Set the optimizer learning rate for subsequent steps."""

    def set_seed(self, seed: int) -> None:
        """Seed any learner-dependent randomness."""

    def train_step(
        self,
        episodes: list[RolloutEpisode],
        algorithm: LearningAlgorithm = LearningAlgorithm.BASIC,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        """Run one learner update from a set of scored episodes."""

    def serialize_state(self, *, checkpoint_root: Path | None = None) -> dict[str, Any]:
        """Return serialized learner state for checkpointing."""

    def restore_state(
        self,
        state: dict[str, Any],
        *,
        checkpoint_root: Path | None = None,
    ) -> None:
        """Restore learner state from persisted metadata."""


class RolloutBackendLike(Protocol):
    """Rollout backend contract used by the Monarch run loop."""

    def generate(
        self,
        prompts: Sequence[str],
        adapter_version: str,
        iteration: int,
    ) -> list[RolloutChoice]:
        """Generate one sample per prompt."""
