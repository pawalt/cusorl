"""Rollout backends for sample generation."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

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

    def __init__(self, learner: object) -> None:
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


@dataclass
class LocalPolicyRolloutBackend:
    """Directly call a learner's generation method for rollout."""

    learner: Any

    def generate(
        self,
        prompts: Sequence[str],
        adapter_version: str,
        iteration: int,
    ) -> list[RolloutChoice]:
        if not hasattr(self.learner, "generate"):
            raise AttributeError("Learner backend does not provide generate()")
        return self.learner.generate(
            list(prompts),
            adapter_version=adapter_version,
            iteration=iteration,
        )


@dataclass
class SglangRolloutBackend:
    """Rollout backend that calls an HTTP SGLang-style completion endpoint."""

    endpoint_url: str
    timeout_seconds: float = 60.0
    generation_config: dict[str, Any] | None = None

    def generate(
        self,
        prompts: Sequence[str],
        adapter_version: str,
        iteration: int,
    ) -> list[RolloutChoice]:
        generated: list[RolloutChoice] = []
        for prompt in prompts:
            generated_text = self._post(prompt)
            generated.append(
                RolloutChoice(
                    prompt=prompt,
                    action=generated_text,
                    action_index=0,
                    probabilities={"text": 1.0},
                    adapter_version=adapter_version,
                    iteration=iteration,
                )
            )
        return generated

    def _post(self, prompt: str) -> str:
        payload = {
            "text": prompt,
            "max_tokens": 64,
        }
        if self.generation_config:
            payload.update(self.generation_config)
        request_payload = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint_url,
            data=request_payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            response_body = json.load(response)
        if isinstance(response_body, dict):
            return (
                str(response_body.get("text", ""))
                or str(response_body.get("output", ""))
                or str(response_body.get("completion", ""))
                or ""
            )
        return ""
