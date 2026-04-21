"""Modal-host adapter for launching a real CUSoRL training request."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

DEFAULT_QWEN_MODEL_ID = "Qwen/Qwen2.5-0.5B"

REMOTE_SRC_PATH = "/opt/cusorl/src"
ARTIFACT_WORKSPACE = "/workspace"

try:
    import modal
except ModuleNotFoundError:
    modal = None


if modal is None:

    def _require_modal() -> None:
        raise RuntimeError(
            "Modal import is unavailable in this environment. Run this example "
            "with `uv run modal run examples/modal_qwen_adapter.py::main`."
        )

    def main() -> None:
        _require_modal()

else:

    class _ModalRuntime:
        """Runtime hook used only by the Modal worker for lightweight telemetry."""

        def __init__(self, workspace_root: Path) -> None:
            self._workspace_root = workspace_root
            self._metric_path = self._workspace_root / "modal-adapter-metrics.jsonl"

        def refresh_adapter(self, manifest) -> None:
            del manifest
            print("Adapter promoted by runner.")

        def publish_metrics(self, run_id: str, metrics: dict[str, Any]) -> None:
            self._workspace_root.mkdir(parents=True, exist_ok=True)
            payload = {"run_id": run_id, **metrics}
            with self._metric_path.open("a", encoding="utf-8") as output_file:
                output_file.write(json.dumps(payload, sort_keys=True) + "\n")

    adapter_volume = modal.Volume.from_name("cusorl-artifacts", create_if_missing=True)
    app = modal.App("cusorl-qwen-modal-adapter")

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(
            "pydantic>=2.11,<3",
            "torch>=2.8,<3",
            "transformers>=4.48,<5",
            "peft>=0.16,<1",
            "accelerate>=1.6,<2",
        )
        .add_local_dir(str(PROJECT_ROOT / "src"), remote_path=REMOTE_SRC_PATH)
    )

    @app.function(
        image=image,
        timeout=60 * 60,
        cpu=6,
        memory=8192,
        ephemeral_disk=524288,
        volumes={ARTIFACT_WORKSPACE: adapter_volume},
    )
    def _run_on_modal(
        plan_payload: dict[str, Any],
        workspace_root: str,
    ) -> dict[str, Any]:
        sys.path.insert(0, REMOTE_SRC_PATH)
        from cusorl.launcher import run_training_plan

        adapter_volume.reload()
        result = run_training_plan(
            plan_payload,
            workspace_root=workspace_root,
            modal_runtime=_ModalRuntime(Path(workspace_root)),
        )
        adapter_volume.commit()
        return result.model_dump(mode="json")

    @app.local_entrypoint()
    def main(
        *,
        tenant_id: str = "modal-tenant",
        project_id: str = "modal-project",
        base_model_family: str = "qwen2_5_0_5b",
        base_checkpoint_hash: str = "sha256:qwen2.5-0.5b",
        run_id: str = "qwen2.5-0.5b-modal",
        run_seed: int = 1,
        algorithm: str = "grpo",
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        episodes_per_iteration: int = 2,
        max_iterations: int = 1,
        learning_rate: float = 2e-4,
        promotion_threshold: float = 0.0,
        workspace_root: str = ARTIFACT_WORKSPACE,
        hf_model_id: str = DEFAULT_QWEN_MODEL_ID,
        hf_device: str = "cpu",
        hf_max_sequence_length: int = 64,
        hf_generation_max_new_tokens: int = 16,
        hf_generation_temperature: float = 0.7,
        hf_generation_top_p: float = 0.95,
        hf_generation_batch_size: int = 2,
    ) -> None:
        payload = {
            "tenant_id": tenant_id,
            "project_id": project_id,
            "base_model_family": base_model_family,
            "base_checkpoint_hash": base_checkpoint_hash,
            "run_id": run_id,
            "run_seed": run_seed,
            "algorithm": algorithm,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "episodes_per_iteration": episodes_per_iteration,
            "max_iterations": max_iterations,
            "learning_rate": learning_rate,
            "promotion_threshold": promotion_threshold,
            "workspace_root": workspace_root,
            "backend": "hf",
            "rollout_backend": "local",
            "hf_model_id": hf_model_id,
            "hf_device": hf_device,
            "hf_max_sequence_length": hf_max_sequence_length,
            "hf_generation_max_new_tokens": hf_generation_max_new_tokens,
            "hf_generation_temperature": hf_generation_temperature,
            "hf_generation_top_p": hf_generation_top_p,
            "hf_generation_batch_size": hf_generation_batch_size,
        }
        result = _run_on_modal.remote(
            plan_payload=payload,
            workspace_root=workspace_root,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
