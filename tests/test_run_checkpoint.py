from cusorl.monarch.models import RunCheckpoint
from cusorl.storage import ModalArtifactStore


def test_run_checkpoint_roundtrip(tmp_path) -> None:
    store = ModalArtifactStore(tmp_path / "workspace")

    checkpoint = RunCheckpoint(
        run_id="run-ckpt",
        tenant_id="tenant-a",
        project_id="project-b",
        base_model_family="glm47",
        base_checkpoint_hash="sha256:base",
        algorithm="grpo",
        run_seed=11,
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.1,
        iterations_target=4,
        iterations_completed=2,
        next_iteration=3,
        active_adapter_version="run-ckpt-iter002",
        best_reward=0.42,
    )
    store.write_run_checkpoint(checkpoint)

    loaded = store.read_run_checkpoint(
        tenant_id="tenant-a",
        project_id="project-b",
        run_id="run-ckpt",
    )
    assert loaded is not None
    assert loaded.base_model_family == "glm47"
    assert loaded.best_reward == 0.42
    assert loaded.next_iteration == 3
