"""Modal adapter for GSM8K-style numeric-reward training."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

REMOTE_SRC_PATH = "/opt/cusorl/src"
ARTIFACT_WORKSPACE = "/workspace"
HF_SECRET = modal.Secret.from_name("huggingface-secret")


class _ModalRuntime:
    """Runtime hook used only by the Modal worker for lightweight telemetry."""

    def __init__(self, workspace_root: Path) -> None:
        self._workspace_root = workspace_root
        self._metric_path = self._workspace_root / "modal-gsm8k-metrics.jsonl"

    def refresh_adapter(self, manifest) -> None:
        del manifest
        print("Adapter promoted by runner.", flush=True)

    def publish_metrics(self, run_id: str, metrics: dict[str, object]) -> None:
        print(
            "iteration_metric",
            json.dumps({"run_id": run_id, **metrics}, sort_keys=True),
        )
        print(
            "iteration={iteration} run={run_id} loss={loss:.6f} "
            "mean_reward={mean_reward:.6f} samples={sample_count} "
            "promoted={promoted}".format(
                iteration=metrics.get("iteration", "unknown"),
                run_id=run_id,
                loss=float(metrics.get("loss", 0.0)),
                mean_reward=float(metrics.get("mean_reward", 0.0)),
                sample_count=metrics.get("sample_count", 0),
                promoted=metrics.get("promoted", False),
            ),
            flush=True,
        )
        self._workspace_root.mkdir(parents=True, exist_ok=True)
        payload = {"run_id": run_id, **metrics}
        with self._metric_path.open("a", encoding="utf-8") as output_file:
            output_file.write(json.dumps(payload, sort_keys=True) + "\n")


adapter_volume = modal.Volume.from_name("cusorl-artifacts", create_if_missing=True)
app = modal.App("cusorl-gsm8k-modal-adapter")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "pydantic>=2.11,<3",
        "torch>=2.8,<3",
        "transformers>=4.48,<5",
        "peft>=0.16,<1",
        "accelerate>=1.6,<2",
        "datasets>=3",
    )
    .add_local_dir(str(PROJECT_ROOT / "src"), remote_path=REMOTE_SRC_PATH)
)


def _build_task_bundle(
    *,
    max_examples: int,
    split: str,
    seed: int,
    dataset_path: str | None,
) -> tuple[tuple[str, ...], dict[str, str]]:
    from cusorl.gsm8k import build_gsm8k_task_bundle

    prompts, _target_actions, expectations = build_gsm8k_task_bundle(
        max_examples=max_examples,
        split=split,
        seed=seed,
        dataset_path=dataset_path,
    )
    return prompts, expectations


def _run_training_impl(
    *,
    run_id: str,
    hf_model_id: str,
    hf_device: str = "auto",
    hf_max_sequence_length: int = 64,
    hf_generation_max_new_tokens: int = 16,
    hf_generation_temperature: float = 0.7,
    hf_generation_top_p: float = 0.95,
    hf_generation_batch_size: int = 2,
    episodes_per_iteration: int = 2,
    max_iterations: int = 1,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    learning_rate: float = 2e-4,
    promotion_threshold: float = 0.0,
    algorithm: str = "grpo",
    max_examples: int = 16,
    split: str = "train",
    seed: int = 0,
    dataset_path: str | None = None,
    workspace_root: str = ARTIFACT_WORKSPACE,
) -> dict[str, Any]:
    from uuid import uuid4
    sys.path.insert(0, REMOTE_SRC_PATH)
    from cusorl.api import TrainingOptions, run_training
    from cusorl.rewards import NumericAnswerReward
    logging.basicConfig(level=logging.INFO, force=True)

    from huggingface_hub.utils import logging as _hub_logging
    from transformers.utils import logging as _transformers_logging

    _hub_logging.set_verbosity_info()
    _transformers_logging.set_verbosity_info()
    _transformers_logging.enable_progress_bar()

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        print(
            "HF_TOKEN secret is present for this container.",
            f"length={len(hf_token)}",
        )
    else:
        print("HF_TOKEN secret is not set; downloads require public access.")

    prompts, expectations = _build_task_bundle(
        max_examples=max_examples,
        split=split,
        seed=seed,
        dataset_path=dataset_path,
    )
    reward_function = NumericAnswerReward(expectations=expectations, default=0.0)
    target_actions = tuple("0" for _ in prompts)
    print(
        "Running GSM8K training:",
        f"run_id={run_id}",
        f"examples={len(prompts)}",
        f"iterations={max_iterations}",
    )

    result = run_training(
        options=TrainingOptions(
            tenant_id="gsm8k-tenant",
            project_id="gsm8k-project",
            base_model_family="qwen2_5_0_5b",
            run_id=run_id or f"gsm8k-run-{uuid4().hex[:8]}",
            run_seed=seed,
            algorithm=algorithm,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            episodes_per_iteration=episodes_per_iteration,
            max_iterations=max_iterations,
            learning_rate=learning_rate,
            promotion_threshold=promotion_threshold,
            batch_size=episodes_per_iteration,
            algorithm_group_size=1,
            resume=False,
            workspace_root=workspace_root,
            metadata={"dataset_split": split, "task": "gsm8k"},
            backend="hf",
            rollout_backend="local",
            hf_model_id=hf_model_id,
            hf_device=hf_device,
            hf_max_sequence_length=hf_max_sequence_length,
            hf_generation_max_new_tokens=hf_generation_max_new_tokens,
            hf_generation_temperature=hf_generation_temperature,
            hf_generation_top_p=hf_generation_top_p,
            hf_generation_batch_size=hf_generation_batch_size,
            prompts=prompts,
            target_actions=target_actions,
        ),
        reward_function=reward_function,
        modal_runtime=_ModalRuntime(Path(workspace_root)),
    )
    return result.model_dump(mode="json")


def _build_modal_function(
    *,
    use_gpu: bool,
) -> Any:
    return app.function(
        image=image,
        timeout=60 * 60,
        cpu=6 if not use_gpu else None,
        gpu="H100" if use_gpu else None,
        memory=32768 if use_gpu else 8192,
        ephemeral_disk=524288,
        volumes={ARTIFACT_WORKSPACE: adapter_volume},
        secrets=[HF_SECRET],
    )


@_build_modal_function(use_gpu=False)
def _run_on_modal_cpu(**kwargs: Any) -> dict[str, Any]:
    return _run_training_impl(**kwargs)


@_build_modal_function(use_gpu=True)
def _run_on_modal_h100(**kwargs: Any) -> dict[str, Any]:
    return _run_training_impl(**kwargs)


def _run_on_modal(
    use_h100: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    if use_h100:
        return _run_on_modal_h100.remote(**kwargs)
    return _run_on_modal_cpu.remote(**kwargs)


@app.local_entrypoint()
def main(
    *,
    run_id: str = "gsm8k-qwen",
    hf_model_id: str = "Qwen/Qwen2.5-0.5B",
    hf_device: str = "cpu",
    hf_max_sequence_length: int = 64,
    hf_generation_max_new_tokens: int = 16,
    hf_generation_temperature: float = 0.7,
    hf_generation_top_p: float = 0.95,
    hf_generation_batch_size: int = 2,
    episodes_per_iteration: int = 2,
    max_iterations: int = 1,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    learning_rate: float = 2e-4,
    promotion_threshold: float = 0.0,
    algorithm: str = "grpo",
    max_examples: int = 16,
    split: str = "train",
    seed: int = 0,
    dataset_path: str | None = None,
    workspace_root: str = ARTIFACT_WORKSPACE,
    use_h100: bool = False,
) -> None:
    result = _run_on_modal(
        use_h100=use_h100,
        run_id=run_id,
        hf_model_id=hf_model_id,
        hf_device=hf_device,
        hf_max_sequence_length=hf_max_sequence_length,
        hf_generation_max_new_tokens=hf_generation_max_new_tokens,
        hf_generation_temperature=hf_generation_temperature,
        hf_generation_top_p=hf_generation_top_p,
        hf_generation_batch_size=hf_generation_batch_size,
        episodes_per_iteration=episodes_per_iteration,
        max_iterations=max_iterations,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        learning_rate=learning_rate,
        promotion_threshold=promotion_threshold,
        algorithm=algorithm,
        max_examples=max_examples,
        split=split,
        seed=seed,
        dataset_path=dataset_path,
        workspace_root=workspace_root,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
