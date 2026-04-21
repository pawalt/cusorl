"""Trajectory records flowing through rollout, reward, and learner steps."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RolloutChoice:
    """A raw rollout output before reward application."""

    prompt: str
    action: str
    action_index: int
    probabilities: dict[str, float]
    adapter_version: str
    iteration: int
    group_id: str | None = None


@dataclass(frozen=True)
class RolloutEpisode:
    """A rollout sample with an attached reward."""

    prompt: str
    action: str
    action_index: int
    probabilities: dict[str, float]
    reward: float
    adapter_version: str
    iteration: int
    group_id: str | None = None
