"""Rollout backends for sample generation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from cusorl.learning.policy import SimplePolicyLearner
from cusorl.learning.trajectory import RolloutChoice


class RolloutBackend(Protocol):
    """Pluggable interface for rollout workers."""

    def generate(
        self,
        prompts: Sequence[str],
        adapter_version: str,
        iteration: int,
    ) -> list[RolloutChoice]:
        """Generate one action per prompt."""


class ToyRolloutBackend:
    """Local rollout backend driven by a policy learner."""

    def __init__(self, learner: SimplePolicyLearner) -> None:
        self.learner = learner

    def generate(
        self,
        prompts: Sequence[str],
        adapter_version: str,
        iteration: int,
    ) -> list[RolloutChoice]:
        return [
            self.learner.select_action(
                prompt=prompt,
                adapter_version=adapter_version,
                iteration=iteration,
            )
            for prompt in prompts
        ]
