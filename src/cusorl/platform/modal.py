"""Thin abstraction around Modal runtime integration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from cusorl.schemas import AdapterManifest


class ModalRuntime(Protocol):
    """Boundary for the outer deployment/runtime layer."""

    def refresh_adapter(self, manifest: AdapterManifest) -> None:
        """Hook called after promotion."""

    def publish_metrics(self, run_id: str, metrics: Mapping[str, object]) -> None:
        """Hook for run telemetry."""


class NoopModalRuntime:
    """Default no-op implementation used for local development and unit tests."""

    def refresh_adapter(self, manifest: AdapterManifest) -> None:
        del manifest

    def publish_metrics(self, run_id: str, metrics: Mapping[str, object]) -> None:
        del run_id, metrics


def publish_payload(
    runtime: ModalRuntime | None,
    run_id: str,
    metrics: Mapping[str, object],
    manifest: AdapterManifest | None = None,
) -> None:
    if runtime is None:
        return
    runtime.publish_metrics(run_id=run_id, metrics=metrics)
    if manifest is not None:
        runtime.refresh_adapter(manifest)
