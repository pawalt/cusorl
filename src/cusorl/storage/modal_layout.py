"""Helpers for stable artifact paths on Modal volumes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath


@dataclass(frozen=True)
class ModalVolumeLayout:
    """Canonical path layout for framework artifacts on Modal volumes."""

    volume_name: str
    root: PurePosixPath = PurePosixPath("/")

    def tenant_root(self, tenant_id: str) -> PurePosixPath:
        return self.root / "tenants" / tenant_id

    def project_root(self, tenant_id: str, project_id: str) -> PurePosixPath:
        return self.tenant_root(tenant_id) / "projects" / project_id

    def base_model_root(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str,
    ) -> PurePosixPath:
        return (
            self.project_root(tenant_id, project_id)
            / "base-models"
            / base_model_family
        )

    def adapter_root(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str,
        adapter_version: str,
    ) -> PurePosixPath:
        return (
            self.base_model_root(tenant_id, project_id, base_model_family)
            / "adapters"
            / adapter_version
        )

    def adapter_manifest_path(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str,
        adapter_version: str,
    ) -> PurePosixPath:
        return (
            self.adapter_root(tenant_id, project_id, base_model_family, adapter_version)
            / "manifest.json"
        )

    def adapter_weights_path(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str,
        adapter_version: str,
    ) -> PurePosixPath:
        return (
            self.adapter_root(tenant_id, project_id, base_model_family, adapter_version)
            / "adapter.safetensors"
        )

    def checkpoint_root(
        self,
        tenant_id: str,
        project_id: str,
        run_id: str,
    ) -> PurePosixPath:
        return (
            self.project_root(tenant_id, project_id)
            / "runs"
            / run_id
            / "checkpoints"
        )
