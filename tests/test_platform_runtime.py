"""Tests for execution callback abstractions."""

from cusorl.platform.modal import (
    ModalRuntime,
    NoopModalRuntime,
)
from cusorl.platform.runtime import (
    ExecutionRuntime,
    NoopExecutionRuntime,
)
from cusorl.schemas import (
    AdapterArtifact,
    AdapterLifecycleState,
    AdapterManifest,
    LoraConfig,
)


def _manifest() -> AdapterManifest:
    return AdapterManifest(
        tenant_id="tenant-a",
        project_id="project-a",
        adapter_version="a1",
        parent_version=None,
        base_model_family="glm47",
        base_checkpoint_hash="sha256:test",
        state=AdapterLifecycleState.ACTIVE,
        backend="megatron",
        serving_target="sglang",
        artifact=AdapterArtifact(
            volume_name="rl-artifacts",
            volume_path="/tenants/tenant-a/projects/project-a/base-models/glm47/adapters/a1",
            manifest_id="manifest-a1",
        ),
        lora=LoraConfig(rank=16, alpha=16, dropout=0.05),
    )


def test_noop_runtime_is_callable() -> None:
    runtime = NoopExecutionRuntime()
    runtime.refresh_adapter(_manifest())
    runtime.publish_metrics(run_id="run-1", metrics={"mean_reward": 1.0})


def test_modal_shim_exports_runtime_protocol_aliases() -> None:
    runtime: ExecutionRuntime = NoopModalRuntime()
    modal_runtime: ModalRuntime = NoopModalRuntime()
    runtime.refresh_adapter(_manifest())
    modal_runtime.publish_metrics(run_id="run-2", metrics={})
