"""Serving abstractions for rollout generation."""

from __future__ import annotations

from cusorl.serving.rollout import RolloutBackend, ToyRolloutBackend

__all__ = ["RolloutBackend", "ToyRolloutBackend"]
