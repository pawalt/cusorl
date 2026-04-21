"""Adapter registry with lifecycle transitions."""

from __future__ import annotations

from cusorl.schemas import AdapterLifecycleState, AdapterManifest
from cusorl.storage import ModalArtifactStore

ALLOWED_TRANSITIONS: dict[AdapterLifecycleState, set[AdapterLifecycleState]] = {
    AdapterLifecycleState.DRAFT: {
        AdapterLifecycleState.TRAINING,
        AdapterLifecycleState.CANDIDATE,
    },
    AdapterLifecycleState.TRAINING: {AdapterLifecycleState.CANDIDATE},
    AdapterLifecycleState.CANDIDATE: {
        AdapterLifecycleState.SHADOW,
        AdapterLifecycleState.ACTIVE,
        AdapterLifecycleState.ARCHIVED,
    },
    AdapterLifecycleState.SHADOW: {
        AdapterLifecycleState.ACTIVE,
        AdapterLifecycleState.ARCHIVED,
    },
    AdapterLifecycleState.ACTIVE: {
        AdapterLifecycleState.ROLLBACK,
        AdapterLifecycleState.ARCHIVED,
    },
    AdapterLifecycleState.ROLLBACK: {
        AdapterLifecycleState.ACTIVE,
        AdapterLifecycleState.ARCHIVED,
    },
    AdapterLifecycleState.ARCHIVED: set(),
}


class AdapterRegistryError(ValueError):
    """Raised when an invalid state transition or missing adapter occurs."""


class AdapterRegistry:
    """Filesystem-backed adapter registry."""

    def __init__(self, artifact_store: ModalArtifactStore) -> None:
        self.artifact_store = artifact_store

    def list_adapters(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str | None = None,
    ) -> list[AdapterManifest]:
        if base_model_family:
            return self._list_for_base(tenant_id, project_id, base_model_family)

        manifests: list[AdapterManifest] = []
        project_root = self.artifact_store.project_root_path(tenant_id, project_id)
        if not project_root.exists():
            return manifests

        for family_dir in project_root.glob("base-models/*/adapters/*/manifest.json"):
            manifest = self.artifact_store.read_manifest(family_dir)
            if manifest is not None:
                manifests.append(manifest)

        return sorted(manifests, key=lambda manifest: manifest.adapter_version)

    def _list_for_base(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str,
    ) -> list[AdapterManifest]:
        manifests: list[AdapterManifest] = []
        base_root = self.artifact_store.base_model_root_path(
            tenant_id,
            project_id,
            base_model_family,
        )
        if not base_root.exists():
            return manifests

        for version_manifest in (base_root / "adapters").glob("*/manifest.json"):
            if version_manifest.name != "manifest.json":
                continue
            manifest = self.artifact_store.read_manifest(version_manifest)
            if manifest is not None:
                manifests.append(manifest)
        return sorted(manifests, key=lambda manifest: manifest.adapter_version)

    def get_adapter(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str,
        adapter_version: str,
    ) -> AdapterManifest | None:
        manifest_path = self.artifact_store.adapter_manifest_path(
            tenant_id,
            project_id,
            base_model_family,
            adapter_version,
        )
        return self.artifact_store.read_manifest(manifest_path)

    def get_active(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str,
    ) -> AdapterManifest | None:
        for manifest in self.list_adapters(
            tenant_id=tenant_id,
            project_id=project_id,
            base_model_family=base_model_family,
        ):
            if manifest.state == AdapterLifecycleState.ACTIVE:
                return manifest
        return None

    def register(self, manifest: AdapterManifest) -> AdapterManifest:
        if self.get_adapter(
            tenant_id=manifest.tenant_id,
            project_id=manifest.project_id,
            base_model_family=manifest.base_model_family,
            adapter_version=manifest.adapter_version,
        ) is not None:
            raise AdapterRegistryError(
                f"Adapter version already exists: {manifest.adapter_version}"
            )
        self.artifact_store.write_manifest(manifest)
        return manifest

    def transition(
        self,
        tenant_id: str,
        project_id: str,
        base_model_family: str,
        adapter_version: str,
        new_state: AdapterLifecycleState,
    ) -> AdapterManifest:
        manifest = self.get_adapter(
            tenant_id=tenant_id,
            project_id=project_id,
            base_model_family=base_model_family,
            adapter_version=adapter_version,
        )
        if manifest is None:
            raise AdapterRegistryError(
                f"Adapter not found: {adapter_version}"
            )

        allowed = ALLOWED_TRANSITIONS.get(manifest.state, set())
        if new_state not in allowed:
            raise AdapterRegistryError(
                f"Cannot transition {manifest.state.value} -> {new_state.value}"
            )

        transitioned = manifest.model_copy(update={"state": new_state})
        self.artifact_store.write_manifest(transitioned)
        return transitioned
