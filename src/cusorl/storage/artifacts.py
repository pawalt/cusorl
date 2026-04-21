"""Filesystem-backed artifact helpers for local development and testing."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cusorl.monarch.models import RunCheckpoint
from cusorl.schemas import AdapterManifest
from cusorl.storage.modal_layout import ModalVolumeLayout


class ModalArtifactStore:
    """Stores adapter manifests and weights in a filesystem hierarchy."""

    def __init__(
        self,
        workspace_root: Path,
        layout: ModalVolumeLayout | None = None,
    ) -> None:
        self.workspace_root = workspace_root
        self.layout = layout or ModalVolumeLayout(volume_name="rl-artifacts")

    def _local(self, volume_path: Path | str) -> Path:
        if isinstance(volume_path, str):
            volume_path = Path(volume_path)
        normalized = str(volume_path.as_posix()).lstrip("/")
        return self.workspace_root / normalized

    def project_root_path(self, tenant_id: str, project_id: str) -> Path:
        return self._local(self.layout.project_root(tenant_id, project_id))

    def base_model_root_path(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str,
    ) -> Path:
        return self._local(
            self.layout.base_model_root(tenant_id, project_id, base_model_family)
        )

    def adapter_root_path(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str,
        adapter_version: str,
    ) -> Path:
        return self._local(
            self.layout.adapter_root(
                tenant_id,
                project_id,
                base_model_family,
                adapter_version,
            )
        )

    def adapter_manifest_path(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str,
        adapter_version: str,
    ) -> Path:
        return self._local(
            self.layout.adapter_manifest_path(
                tenant_id,
                project_id,
                base_model_family,
                adapter_version,
            )
        )

    def adapter_weights_path(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str,
        adapter_version: str,
    ) -> Path:
        return self._local(
            self.layout.adapter_weights_path(
                tenant_id,
                project_id,
                base_model_family,
                adapter_version,
            )
        )

    def run_metrics_path(self, tenant_id: str, project_id: str, run_id: str) -> Path:
        root = self._local(self.layout.project_root(tenant_id, project_id))
        return root / "runs" / run_id / "metrics.jsonl"

    def run_root_path(
        self,
        tenant_id: str,
        project_id: str,
        run_id: str,
    ) -> Path:
        return (
            self._local(self.layout.project_root(tenant_id, project_id))
            / "runs"
            / run_id
        )

    def run_checkpoint_root_path(
        self,
        tenant_id: str,
        project_id: str,
        run_id: str,
    ) -> Path:
        return self._local(self.layout.checkpoint_root(tenant_id, project_id, run_id))

    def run_checkpoint_path(
        self,
        tenant_id: str,
        project_id: str,
        run_id: str,
    ) -> Path:
        return (
            self.run_checkpoint_root_path(tenant_id, project_id, run_id)
            / "checkpoint.json"
        )

    def write_manifest(self, manifest: AdapterManifest) -> Path:
        payload = manifest.model_dump(mode="json")
        payload["created_at"] = payload["created_at"] or datetime.now(
            tz=UTC
        ).isoformat()

        path = self.adapter_manifest_path(
            manifest.tenant_id,
            manifest.project_id,
            manifest.base_model_family,
            manifest.adapter_version,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, sort_keys=True)
        return path

    def read_manifest(self, manifest_path: Path) -> AdapterManifest | None:
        if not manifest_path.exists():
            return None
        with manifest_path.open("r", encoding="utf-8") as file:
            return AdapterManifest.model_validate(json.load(file))

    def write_weights(
        self,
        manifest: AdapterManifest,
        weights_state: dict[str, Any],
    ) -> Path:
        payload = {
            "adapter_version": manifest.adapter_version,
            "tenant_id": manifest.tenant_id,
            "project_id": manifest.project_id,
            "state": manifest.state.value,
            "weights": weights_state,
            "updated_at": datetime.now(tz=UTC).isoformat(),
        }

        path = self.adapter_weights_path(
            manifest.tenant_id,
            manifest.project_id,
            manifest.base_model_family,
            manifest.adapter_version,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, sort_keys=True)
        return path

    def read_weights(self, manifest: AdapterManifest) -> dict[str, Any] | None:
        path = self.adapter_weights_path(
            manifest.tenant_id,
            manifest.project_id,
            manifest.base_model_family,
            manifest.adapter_version,
        )
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def append_run_metric(
        self,
        tenant_id: str,
        project_id: str,
        run_id: str,
        payload: dict[str, Any],
    ) -> None:
        path = self.run_metrics_path(tenant_id, project_id, run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(payload, sort_keys=True) + "\n")

    def write_run_checkpoint(self, checkpoint: RunCheckpoint) -> Path:
        payload = checkpoint.model_dump(mode="json")
        payload["updated_at"] = datetime.now(tz=UTC).isoformat()
        if payload["created_at"] is None:
            payload["created_at"] = payload["updated_at"]

        path = self.run_checkpoint_path(
            tenant_id=checkpoint.tenant_id,
            project_id=checkpoint.project_id,
            run_id=checkpoint.run_id,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, sort_keys=True)
        return path

    def read_run_checkpoint(
        self,
        tenant_id: str,
        project_id: str,
        run_id: str,
    ) -> RunCheckpoint | None:
        path = self.run_checkpoint_path(
            tenant_id=tenant_id,
            project_id=project_id,
            run_id=run_id,
        )
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as file:
            return RunCheckpoint.model_validate(json.load(file))
