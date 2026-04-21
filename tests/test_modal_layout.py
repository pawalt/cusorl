from pathlib import PurePosixPath

from cusorl.storage import ModalVolumeLayout


def test_modal_volume_layout_produces_stable_adapter_paths() -> None:
    layout = ModalVolumeLayout(volume_name="rl-artifacts")

    root = layout.adapter_root(
        tenant_id="tenant-a",
        project_id="project-r1",
        base_model_family="glm47_flash",
        adapter_version="a18",
    )

    assert root == PurePosixPath(
        "/tenants/tenant-a/projects/project-r1/base-models/glm47_flash/adapters/a18"
    )
    assert layout.adapter_manifest_path(
        "tenant-a", "project-r1", "glm47_flash", "a18"
    ) == root / "manifest.json"
    assert layout.adapter_weights_path(
        "tenant-a", "project-r1", "glm47_flash", "a18"
    ) == root / "adapter.safetensors"


def test_modal_volume_layout_checkpoint_root_is_run_scoped() -> None:
    layout = ModalVolumeLayout(volume_name="rl-artifacts")

    assert layout.checkpoint_root("tenant-a", "project-r1", "run-42") == PurePosixPath(
        "/tenants/tenant-a/projects/project-r1/runs/run-42/checkpoints"
    )
