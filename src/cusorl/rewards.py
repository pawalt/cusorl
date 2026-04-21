"""Reward function contracts used by Monarch-runner to evaluate rollout output."""

from __future__ import annotations

import re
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


class NumericAnswerReward:
    """Reward by matching numeric answers extracted from model output.

    `KeywordReward` is useful for synthetic tasks with exact text matches.
    `NumericAnswerReward` is better for math tasks where the key signal is
    the final numeric value.
    """

    def __init__(self, expectations: Mapping[str, str], default: float = 0.0) -> None:
        self.expectations = dict(expectations)
        self.default = float(default)

    @staticmethod
    def _extract_number(text: str, *, require_marker: bool = False) -> float | None:
        if not text:
            return None

        marked_match = re.findall(
            r"####\s*([-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)",
            text,
        )
        if marked_match:
            number_text = marked_match[-1]
        elif require_marker:
            return None
        else:
            number_match = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?", text)
            if not number_match:
                return None
            number_text = number_match[-1]

        try:
            return float(number_text.replace(",", ""))
        except ValueError:
            return None

    @staticmethod
    def _as_float(value: str) -> float | None:
        normalized = value.strip().replace(",", "")
        match = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?", normalized)
        if not match:
            return None
        return float(match[-1])

    def score(self, prompt: str, action: str, metadata: Mapping[str, object]) -> float:
        del metadata
        expected_raw = self.expectations.get(prompt)
        if expected_raw is None:
            return self.default
        expected = self._as_float(expected_raw)
        require_marker = "####" in expected_raw
        predicted = self._extract_number(action, require_marker=require_marker)
        if expected is None or predicted is None:
            return self.default
        return 1.0 if abs(predicted - expected) <= 1e-6 else 0.0
