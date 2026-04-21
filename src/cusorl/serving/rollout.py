"""Rollout backends for sample generation."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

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
    """Rollout backend that calls SGLang HTTP generation endpoints."""

    endpoint_url: str
    timeout_seconds: float = 60.0
    generation_config: dict[str, Any] | None = None
    adapter_request_field: str = "lora_path"

    def generate(
        self,
        prompts: Sequence[str],
        adapter_version: str,
        iteration: int,
    ) -> list[RolloutChoice]:
        generated: list[RolloutChoice] = []
        for prompt in prompts:
            generated_text = self._post(prompt, adapter_version=adapter_version)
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

    def _post(self, prompt: str, *, adapter_version: str) -> str:
        sampling_params = {"max_new_tokens": 64}
        if self.generation_config:
            sampling_params.update(self.generation_config)
        if "max_tokens" in sampling_params:
            sampling_params["max_new_tokens"] = sampling_params.pop("max_tokens")

        payload = {
            "text": prompt,
            "sampling_params": sampling_params,
            self.adapter_request_field: adapter_version,
            # Preserve a flat alias for simple test doubles that don't inspect
            # the nested SGLang sampling payload.
            "max_new_tokens": sampling_params.get("max_new_tokens", 64),
        }
        for key in ("temperature", "top_p", "top_k"):
            if key in sampling_params:
                payload[key] = sampling_params[key]

        request_payload = json.dumps(payload).encode("utf-8")
        response_body = self._request_payload(payload=request_payload)
        if isinstance(response_body, list):
            if not response_body:
                return ""
            first = response_body[0]
            if isinstance(first, dict):
                return self._extract_text(first)
            return str(first)
        if not isinstance(response_body, dict):
            return ""

        return self._extract_text(response_body)

    def _request_payload(self, payload: bytes) -> dict[str, Any] | list[Any]:
        primary_endpoints = self._candidate_endpoints()

        last_error: Exception | None = None
        for endpoint in primary_endpoints:
            request = urllib.request.Request(
                endpoint,
                data=payload,
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(
                    request,
                    timeout=self.timeout_seconds,
                ) as response:
                    return json.load(response)
            except Exception as exc:  # noqa: BLE001
                last_error = exc

        if last_error is not None:
            raise RuntimeError(
                f"failed to call sglang endpoint(s): "
                f"{self.endpoint_url!r}; last_error={last_error}"
            ) from last_error
        return {}

    def _candidate_endpoints(self) -> list[str]:
        parsed = urlparse(self.endpoint_url)
        if parsed.path and parsed.path not in {"", "/"}:
            return [self.endpoint_url]

        base = self.endpoint_url.rstrip("/")
        return [
            f"{base}/generate",
            f"{base}/v1/completions",
            self.endpoint_url,
        ]

    @staticmethod
    def _extract_text(response: dict[str, Any]) -> str:
        choice = None
        if "choices" in response:
            choices = response["choices"]
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    choice = first.get(
                        "text",
                        first.get("output", first.get("content")),
                    )
                    if (
                        choice is None
                        and "message" in first
                        and isinstance(first["message"], dict)
                    ):
                        choice = first["message"].get("content", "")
                else:
                    choice = first

        for key in ("text", "output", "completion"):
            value = response.get(key)
            if value:
                if isinstance(value, list):
                    if not value:
                        return ""
                    first = value[0]
                    if isinstance(first, dict):
                        return str(first.get("text", first))
                    return str(first)
                return str(value)

        if choice is not None:
            return str(choice)

        return ""
