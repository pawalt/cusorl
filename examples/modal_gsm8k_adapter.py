"""Clustered Modal GSM8K example with trainer on rank 0 and SGLang on rank 1."""

# pyright: reportCallIssue=false

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import modal
import modal.experimental

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

REMOTE_SRC_PATH = "/opt/cusorl/src"
ARTIFACT_WORKSPACE = "/workspace"
COORDINATION_ROOT = "coordination"
ROLLOUT_PORT = 30000
ROLLOUT_STAGING_ROOT = Path("/tmp/cusorl-rollout-adapters")
HF_SECRET = modal.Secret.from_name("huggingface-secret")


def _coordination_dir(workspace_root: str, run_id: str) -> Path:
    return Path(workspace_root) / COORDINATION_ROOT / run_id


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(dict(payload), output_file, indent=2, sort_keys=True)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as input_file:
        raw = json.load(input_file)
    if not isinstance(raw, dict):
        raise TypeError(f"expected JSON object in {path}")
    return raw


def _metric_float(metrics: Mapping[str, object], key: str) -> float:
    value = metrics.get(key)
    if isinstance(value, int | float):
        return float(value)
    return 0.0


def _post_json(
    url: str,
    payload: Mapping[str, object],
    timeout_seconds: float = 60.0,
) -> Any:
    request = urllib.request.Request(
        url,
        data=json.dumps(dict(payload)).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"{exc.code} {exc.reason} from {url}: {detail}"
        ) from exc


def _wait_for_http(url: str, *, timeout_seconds: float = 1800.0) -> None:
    deadline = time.time() + timeout_seconds
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5.0):
                return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(2.0)
    raise RuntimeError(f"timed out waiting for {url}: {last_error}")


def _stream_subprocess_output(
    process: subprocess.Popen[str],
    prefix: str,
) -> threading.Thread:
    def _forward() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            print(f"{prefix}{line.rstrip()}", flush=True)

    thread = threading.Thread(target=_forward, daemon=True)
    thread.start()
    return thread


def _stage_rollout_adapter(
    *,
    adapter_version: str,
    source_root: Path,
) -> Path:
    destination_root = ROLLOUT_STAGING_ROOT / adapter_version
    if destination_root.exists():
        shutil.rmtree(destination_root)
    destination_root.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_root, destination_root)
    return destination_root


def _get_cluster_context() -> tuple[int, list[str]]:
    info = modal.experimental.get_cluster_info()
    ips = info.container_ipv4_ips or info.container_ips
    return info.rank, list(ips)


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


class _TrainerRuntime:
    """Runtime hook that asks the rollout node to load promoted adapters."""

    def __init__(
        self,
        *,
        workspace_root: str,
        run_id: str,
    ) -> None:
        self._workspace_root = Path(workspace_root)
        self._coordination_dir = _coordination_dir(workspace_root, run_id)
        self._metric_path = self._workspace_root / "modal-gsm8k-metrics.jsonl"

    def refresh_adapter(self, manifest) -> None:
        adapter_root = (
            self._workspace_root / manifest.artifact.volume_path / "adapter_peft"
        )
        if not adapter_root.exists():
            raise RuntimeError(
                f"missing PEFT adapter directory for {manifest.adapter_version}"
            )

        request_path = self._coordination_dir / f"load-{manifest.adapter_version}.json"
        ack_path = self._coordination_dir / f"load-{manifest.adapter_version}.ack.json"
        if ack_path.exists():
            return

        _write_json(
            request_path,
            {
                "adapter_version": manifest.adapter_version,
                "lora_name": manifest.adapter_version,
                "lora_path": str(adapter_root),
            },
        )
        adapter_volume.commit()

        deadline = time.time() + 1800.0
        while time.time() < deadline:
            adapter_volume.reload()
            if ack_path.exists():
                ack = _read_json(ack_path)
                if ack.get("status") != "ok":
                    raise RuntimeError(
                        "rollout node failed loading "
                        f"{manifest.adapter_version}: {ack}"
                    )
                print(
                    "SGLang loaded adapter",
                    f"adapter={manifest.adapter_version}",
                    flush=True,
                )
                return
            time.sleep(2.0)
        raise RuntimeError(
            f"timed out waiting for rollout to load {manifest.adapter_version}"
        )

    def publish_metrics(self, run_id: str, metrics: Mapping[str, object]) -> None:
        payload = {"run_id": run_id, **metrics}
        print("iteration_metric", json.dumps(payload, sort_keys=True), flush=True)
        print(
            "iteration={iteration} run={run_id} loss={loss:.6f} "
            "mean_reward={mean_reward:.6f} "
            "samples={sample_count} promoted={promoted}".format(
                iteration=metrics.get("iteration", "unknown"),
                run_id=run_id,
                loss=_metric_float(metrics, "loss"),
                mean_reward=_metric_float(metrics, "mean_reward"),
                sample_count=metrics.get("sample_count", 0),
                promoted=metrics.get("promoted", False),
            ),
            flush=True,
        )
        self._metric_path.parent.mkdir(parents=True, exist_ok=True)
        with self._metric_path.open("a", encoding="utf-8") as output_file:
            output_file.write(json.dumps(payload, sort_keys=True) + "\n")


def _run_training_role(
    *,
    run_id: str,
    rollout_host: str,
    hf_model_id: str,
    hf_device: str,
    hf_max_sequence_length: int,
    hf_generation_max_new_tokens: int,
    hf_generation_temperature: float,
    hf_generation_top_p: float,
    hf_generation_batch_size: int,
    episodes_per_iteration: int,
    max_iterations: int,
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
    learning_rate: float,
    promotion_threshold: float,
    algorithm: str,
    max_examples: int,
    split: str,
    seed: int,
    dataset_path: str | None,
    workspace_root: str,
) -> dict[str, Any]:
    sys.path.insert(0, REMOTE_SRC_PATH)
    logging.basicConfig(level=logging.INFO, force=True)

    from huggingface_hub.utils import logging as hub_logging
    from transformers.utils import logging as transformers_logging

    from cusorl.api import TrainingOptions, run_training
    from cusorl.rewards import NumericAnswerReward

    hub_logging.set_verbosity_info()
    transformers_logging.set_verbosity_info()
    transformers_logging.enable_progress_bar()

    prompts, expectations = _build_task_bundle(
        max_examples=max_examples,
        split=split,
        seed=seed,
        dataset_path=dataset_path,
    )
    reward_function = NumericAnswerReward(expectations=expectations, default=0.0)
    rollout_endpoint = f"http://{rollout_host}:{ROLLOUT_PORT}"
    _wait_for_http(f"{rollout_endpoint}/health_generate", timeout_seconds=1800.0)

    print(
        "Launching clustered GSM8K training",
        f"run_id={run_id}",
        f"rollout_endpoint={rollout_endpoint}",
        f"examples={len(prompts)}",
        f"iterations={max_iterations}",
        flush=True,
    )
    try:
        result = run_training(
            options=TrainingOptions(
                tenant_id="gsm8k-tenant",
                project_id="gsm8k-project",
                base_model_family="qwen2_5_0_5b",
                base_checkpoint_hash=f"hf:{hf_model_id}",
                run_id=run_id,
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
                rollout_backend="sglang",
                rollout_sglang_endpoint=rollout_endpoint,
                hf_model_id=hf_model_id,
                hf_device=hf_device,
                hf_max_sequence_length=hf_max_sequence_length,
                hf_generation_max_new_tokens=hf_generation_max_new_tokens,
                hf_generation_temperature=hf_generation_temperature,
                hf_generation_top_p=hf_generation_top_p,
                hf_generation_batch_size=hf_generation_batch_size,
                prompts=prompts,
                target_actions=tuple("0" for _ in prompts),
            ),
            reward_function=reward_function,
            modal_runtime=_TrainerRuntime(workspace_root=workspace_root, run_id=run_id),
        )
    except Exception:  # noqa: BLE001
        print("[trainer] training role failed", flush=True)
        traceback.print_exc()
        raise
    print(
        "training_result",
        json.dumps(result.model_dump(mode="json"), sort_keys=True),
        flush=True,
    )
    adapter_volume.commit()
    return result.model_dump(mode="json")


def _run_rollout_role(
    *,
    rank: int,
    host_ip: str,
    run_id: str,
    hf_model_id: str,
    hf_max_sequence_length: int,
    lora_rank: int,
    workspace_root: str,
) -> dict[str, Any]:
    coordination_dir = _coordination_dir(workspace_root, run_id)
    stop_path = coordination_dir / "stop"
    seen_requests: set[str] = set()

    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        hf_model_id,
        "--host",
        "0.0.0.0",
        "--port",
        str(ROLLOUT_PORT),
        "--enable-lora",
        "--max-loras-per-batch",
        "4",
        "--max-loaded-loras",
        "16",
        "--max-lora-rank",
        str(lora_rank),
        "--lora-target-modules",
        "all",
        "--context-length",
        str(hf_max_sequence_length),
        "--log-level",
        "info",
    ]
    print(f"[rank {rank}] launching sglang: {' '.join(command)}", flush=True)
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=os.environ.copy(),
    )
    stream_thread = _stream_subprocess_output(process, "[sglang] ")

    try:
        _wait_for_http(
            f"http://127.0.0.1:{ROLLOUT_PORT}/health_generate",
            timeout_seconds=1800.0,
        )
        print(
            f"[rank {rank}] SGLang ready at http://{host_ip}:{ROLLOUT_PORT}",
            flush=True,
        )

        while True:
            adapter_volume.reload()
            if stop_path.exists():
                print(f"[rank {rank}] stop signal received", flush=True)
                break

            for request_path in sorted(coordination_dir.glob("load-*.json")):
                if request_path.name.endswith(".ack.json"):
                    continue
                if request_path.name in seen_requests:
                    continue
                request = _read_json(request_path)
                adapter_version = str(request["adapter_version"])
                source_adapter_root = Path(str(request["lora_path"]))
                staged_adapter_root = _stage_rollout_adapter(
                    adapter_version=adapter_version,
                    source_root=source_adapter_root,
                )
                ack_path = coordination_dir / f"load-{adapter_version}.ack.json"
                print(
                    f"[rank {rank}] loading adapter into SGLang",
                    f"adapter={adapter_version}",
                    f"source={source_adapter_root}",
                    f"staged={staged_adapter_root}",
                    flush=True,
                )
                try:
                    response = _post_json(
                        f"http://127.0.0.1:{ROLLOUT_PORT}/load_lora_adapter",
                        {
                            "lora_name": request["lora_name"],
                            "lora_path": str(staged_adapter_root),
                        },
                        timeout_seconds=300.0,
                    )
                    _write_json(
                        ack_path,
                        {
                            "status": "ok",
                            "adapter_version": adapter_version,
                            "response": response,
                        },
                    )
                except Exception as exc:  # noqa: BLE001
                    _write_json(
                        ack_path,
                        {
                            "status": "error",
                            "adapter_version": adapter_version,
                            "detail": str(exc),
                        },
                    )
                    adapter_volume.commit()
                    raise
                adapter_volume.commit()
                seen_requests.add(request_path.name)
            time.sleep(2.0)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=30)
        stream_thread.join(timeout=1.0)

    return {"role": "rollout", "state": "stopped"}


adapter_volume = modal.Volume.from_name("cusorl-artifacts", create_if_missing=True)
app = modal.App("cusorl-gsm8k-sglang-cluster")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install(
        "libnuma1",
        "libibverbs-dev",
        "libibverbs1",
        "libhwloc15",
        "libnl-route-3-200",
    )
    .uv_pip_install(
        "pydantic>=2.11,<3",
        "torch>=2.8,<3",
        "transformers>=4.48,<5",
        "peft>=0.16,<1",
        "accelerate>=1.6,<2",
        "datasets>=3",
        "sglang>=0.4,<1",
    )
    .add_local_dir(str(PROJECT_ROOT / "src"), remote_path=REMOTE_SRC_PATH)
)


@app.function(
    image=image,
    gpu="H100:8",
    timeout=4 * 60 * 60,
    cpu=8,
    memory=65536,
    ephemeral_disk=524288,
    volumes={ARTIFACT_WORKSPACE: adapter_volume},
    secrets=[HF_SECRET],
    experimental_options={"efa_enabled": True},
)
@modal.experimental.clustered(size=2, rdma=True)
def run_clustered_gsm8k(
    *,
    run_id: str,
    hf_model_id: str,
    hf_device: str = "cuda",
    hf_max_sequence_length: int = 512,
    hf_generation_max_new_tokens: int = 128,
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
    rank, ips = _get_cluster_context()
    if len(ips) != 2:
        raise RuntimeError(f"expected a 2-node cluster, got {len(ips)} node(s)")

    if rank == 1:
        return _run_rollout_role(
            rank=rank,
            host_ip=ips[rank],
            run_id=run_id,
            hf_model_id=hf_model_id,
            hf_max_sequence_length=hf_max_sequence_length,
            lora_rank=lora_rank,
            workspace_root=workspace_root,
        )

    try:
        result = _run_training_role(
            run_id=run_id,
            rollout_host=ips[1],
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
        return result
    finally:
        _write_json(
            _coordination_dir(workspace_root, run_id) / "stop",
            {"run_id": run_id, "stopped_at": time.time()},
        )
        adapter_volume.commit()


@app.local_entrypoint()
def main(
    *,
    run_id: str = "gsm8k-qwen-sglang",
    hf_model_id: str = "Qwen/Qwen2.5-0.5B",
    hf_device: str = "cuda",
    hf_max_sequence_length: int = 512,
    hf_generation_max_new_tokens: int = 128,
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
) -> None:
    result = run_clustered_gsm8k.remote(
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
