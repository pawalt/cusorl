from pydantic import ValidationError

from cusorl.schemas import (
    AdapterArtifact,
    AdapterLifecycleState,
    AdapterManifest,
    LoraConfig,
)


def test_adapter_manifest_accepts_valid_payload() -> None:
    manifest = AdapterManifest(
        tenant_id="tenant-a",
        project_id="project-r1",
        adapter_version="a18",
        parent_version="a17",
        base_model_family="glm47_flash",
        base_checkpoint_hash="sha256:abc123",
        state=AdapterLifecycleState.CANDIDATE,
        backend="megatron",
        serving_target="sglang",
        artifact=AdapterArtifact(
            volume_name="rl-artifacts",
            volume_path="/tenants/tenant-a/projects/project-r1/base-models/glm47_flash/adapters/a18",
            manifest_id="manifest_a18",
        ),
        lora=LoraConfig(rank=128, alpha=32, dropout=0.05),
    )

    assert manifest.schema_version == "adapter_manifest.v1"
    assert manifest.state is AdapterLifecycleState.CANDIDATE
    assert manifest.artifact.volume_name == "rl-artifacts"


def test_adapter_manifest_rejects_unknown_fields() -> None:
    try:
        AdapterManifest(
            tenant_id="tenant-a",
            project_id="project-r1",
            adapter_version="a18",
            base_model_family="glm47_flash",
            base_checkpoint_hash="sha256:abc123",
            state=AdapterLifecycleState.ACTIVE,
            backend="megatron",
            serving_target="sglang",
            artifact=AdapterArtifact(
                volume_name="rl-artifacts",
                volume_path="/tenants/tenant-a/projects/project-r1/base-models/glm47_flash/adapters/a18",
                manifest_id="manifest_a18",
            ),
            lora=LoraConfig(rank=128, alpha=32, dropout=0.05),
            unexpected="nope",
        )
    except ValidationError:
        return

    raise AssertionError("Expected unknown fields to be rejected")
