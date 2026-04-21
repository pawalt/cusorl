from pathlib import Path

from cusorl.monarch.registry import AdapterRegistry
from cusorl.schemas import (
    AdapterArtifact,
    AdapterLifecycleState,
    AdapterManifest,
    LoraConfig,
)
from cusorl.storage import ModalArtifactStore


def build_manifest(
    tenant_id: str,
    project_id: str,
    base_model_family: str,
    adapter_version: str,
    state: AdapterLifecycleState,
) -> AdapterManifest:
    return AdapterManifest(
        tenant_id=tenant_id,
        project_id=project_id,
        adapter_version=adapter_version,
        parent_version=None,
        base_model_family=base_model_family,
        base_checkpoint_hash="sha256:base",
        state=state,
        backend="megatron",
        serving_target="sglang",
        artifact=AdapterArtifact(
            volume_name="rl-artifacts",
            volume_path="/".join(
                [
                    "tenants",
                    tenant_id,
                    "projects",
                    project_id,
                    "base-models",
                    base_model_family,
                    "adapters",
                    adapter_version,
                ]
            ),
            manifest_id=adapter_version,
        ),
        lora=LoraConfig(rank=16, alpha=32, dropout=0.0),
    )


def test_registry_enforces_transition_rules(tmp_path: Path) -> None:
    store = ModalArtifactStore(tmp_path / "artifacts")
    registry = AdapterRegistry(store)

    manifest = build_manifest(
        "tenant", "project", "glm", "adapter-1", AdapterLifecycleState.DRAFT
    )
    registry.register(manifest)

    active = registry.transition(
        tenant_id="tenant",
        project_id="project",
        base_model_family="glm",
        adapter_version="adapter-1",
        new_state=AdapterLifecycleState.CANDIDATE,
    )
    assert active.state == AdapterLifecycleState.CANDIDATE

    with_run = registry.transition(
        tenant_id="tenant",
        project_id="project",
        base_model_family="glm",
        adapter_version="adapter-1",
        new_state=AdapterLifecycleState.ACTIVE,
    )
    assert with_run.state == AdapterLifecycleState.ACTIVE


def test_get_active_adapter_returns_most_recent(tmp_path: Path) -> None:
    store = ModalArtifactStore(tmp_path / "artifacts")
    registry = AdapterRegistry(store)

    registry.register(
        build_manifest(
            "tenant", "project", "glm", "adapter-a", AdapterLifecycleState.ACTIVE
        )
    )
    registry.register(
        build_manifest(
            "tenant",
            "project",
            "glm",
            "adapter-b",
            AdapterLifecycleState.CANDIDATE,
        )
    )

    active = registry.get_active("tenant", "project", "glm")
    assert active is not None
    assert active.adapter_version == "adapter-a"
