"""Reward function contracts used by Monarch-runner to evaluate rollout output."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol


class RewardFunction(Protocol):
    """Contract for deterministic or external reward evaluators."""

    def score(
        self,
        prompt: str,
        action: str,
        metadata: Mapping[str, object],
    ) -> float:
        """Return a scalar reward for a prompt/action pair."""


class ConstantReward:
    """Reward function that always returns the same value."""

    def __init__(self, value: float) -> None:
        self.value = value

    def score(self, prompt: str, action: str, metadata: Mapping[str, object]) -> float:
        del prompt, action, metadata
        return float(self.value)


class KeywordReward:
    """Reward based on exact expected string match."""

    def __init__(self, expectations: Mapping[str, str], default: float = 0.0) -> None:
        self.expectations = dict(expectations)
        self.default = default

    def score(self, prompt: str, action: str, metadata: Mapping[str, object]) -> float:
        del metadata
        expected = self.expectations.get(prompt)
        if expected is None:
            return self.default
        return 1.0 if action == expected else 0.0


class WeightedReward:
    """Linear blend of multiple reward functions."""

    def __init__(self, terms: Mapping[RewardFunction, float]) -> None:
        if not terms:
            raise ValueError("WeightedReward requires at least one term")
        self.terms = dict(terms)

    def score(self, prompt: str, action: str, metadata: Mapping[str, object]) -> float:
        total = 0.0
        weight_sum = 0.0

        for term, weight in self.terms.items():
            total += weight * term.score(prompt, action, metadata)
            weight_sum += weight

        if weight_sum == 0.0:
            return 0.0
        return total / weight_sum
