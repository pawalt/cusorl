"""Core execution callback abstractions used by the training runtime."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from cusorl.schemas import AdapterManifest


class ExecutionRuntime(Protocol):
    """Boundary for deployment/runtime side effects outside Monarch."""

    def refresh_adapter(self, manifest: AdapterManifest) -> None:
        """Hook called after an adapter candidate is promoted."""

    def publish_metrics(self, run_id: str, metrics: Mapping[str, object]) -> None:
        """Hook for run telemetry."""


class NoopExecutionRuntime:
    """Default no-op implementation for local execution and tests."""

    def refresh_adapter(self, manifest: AdapterManifest) -> None:
        del manifest

    def publish_metrics(self, run_id: str, metrics: Mapping[str, object]) -> None:
        del run_id, metrics
