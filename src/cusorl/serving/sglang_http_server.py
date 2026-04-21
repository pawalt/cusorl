"""Minimal SGLang-compatible test double for active LoRA checkpoints."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

from cusorl.learning.interfaces import LearnerProtocol
from cusorl.monarch.registry import AdapterRegistry
from cusorl.storage import ModalArtifactStore

DEFAULT_STOP_CHECK_SECONDS = 0.25


@dataclass(frozen=True)
class SgLangServerConfig:
    """Configuration for the lightweight SGLang-compatible inference service."""

    workspace_root: str
    tenant_id: str
    project_id: str
    base_model_family: str
    hf_model_id: str
    hf_device: str = "auto"
    hf_max_sequence_length: int = 64
    hf_generation_max_new_tokens: int = 16
    hf_generation_temperature: float = 0.7
    hf_generation_top_p: float = 0.95
    hf_generation_batch_size: int = 4
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "qkv",
        "o_proj",
        "down_proj",
        "up_proj",
        "gate_proj",
    )
    host: str = "0.0.0.0"
    port: int = 8000
    endpoint: str = "/generate"


class SgLangAdapterServer:
    """Serve active adapter generations over a tiny HTTP endpoint."""

    def __init__(
        self,
        *,
        config: SgLangServerConfig,
        learner_factory: Callable[[], LearnerProtocol] | None = None,
    ) -> None:
        self.config = config
        self._workspace_root = Path(config.workspace_root)
        self._artifact_store = ModalArtifactStore(self._workspace_root)
        self._registry = AdapterRegistry(self._artifact_store)
        self._lock = threading.Lock()
        self._learner: LearnerProtocol | None = None
        self._active_adapter_version: str | None = None
        self._http_server: ThreadingHTTPServer | None = None
        self._stop = threading.Event()
        self._learner_factory = learner_factory or self._default_learner_factory

    def serve(self) -> None:
        """Start the server and block until ``stop`` is called."""
        handler = self._make_handler()
        self._http_server = ThreadingHTTPServer(
            (self.config.host, self.config.port),
            handler,
        )
        print(
            "SGLang adapter server listening",
            f"url=http://{self.config.host}:{self._http_server.server_port}{self.config.endpoint}",
            flush=True,
        )
        self._http_server.serve_forever(poll_interval=0.25)

    def stop(self) -> None:
        """Stop serving and close listening sockets."""
        self._stop.set()
        if self._http_server is None:
            return
        self._http_server.shutdown()
        self._http_server.server_close()
        self._http_server = None

    def serve_until_stop_file(
        self,
        stop_file: Path,
        *,
        stop_poll_seconds: float = DEFAULT_STOP_CHECK_SECONDS,
    ) -> None:
        """Serve until ``stop_file`` appears on disk."""

        def _monitor_stop() -> None:
            while not self._stop.is_set():
                if stop_file.exists():
                    self.stop()
                    return
                time.sleep(stop_poll_seconds)

        server_thread = threading.Thread(target=self.serve, daemon=True)
        monitor_thread = threading.Thread(target=_monitor_stop, daemon=True)
        server_thread.start()
        monitor_thread.start()
        server_thread.join()
        monitor_thread.join(timeout=1.0)

    def _default_learner_factory(self) -> LearnerProtocol:
        from cusorl.learning.huggingface import HuggingFacePolicyLearner

        return HuggingFacePolicyLearner(
            model_id=self.config.hf_model_id,
            device=self.config.hf_device,
            max_sequence_length=self.config.hf_max_sequence_length,
            lora_rank=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            lora_target_modules=self.config.lora_target_modules,
            generation_max_new_tokens=self.config.hf_generation_max_new_tokens,
            generation_temperature=self.config.hf_generation_temperature,
            generation_top_p=self.config.hf_generation_top_p,
            generation_batch_size=self.config.hf_generation_batch_size,
            learning_rate=5e-4,
        )

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class _Handler(BaseHTTPRequestHandler):
            server_version = "CusorlSgLang/0.1"

            def do_POST(self) -> None:  # noqa: N802
                request_path = self.path.split("?", 1)[0]
                if request_path in {"/load_lora_adapter", "/unload_lora_adapter"}:
                    self._write_json(200, {"success": True, "loaded_adapters": {}})
                    return

                supported_paths = {
                    server.config.endpoint,
                    "/generate",
                    "/v1/completions",
                }
                if request_path not in supported_paths:
                    self._write_json(
                        404,
                        {"error": f"unknown endpoint: {self.path}"},
                    )
                    return

                try:
                    payload: dict[str, Any] = _read_json_body(self)
                except (ValueError, TypeError) as exc:
                    self._write_json(400, {"error": "invalid_json", "detail": str(exc)})
                    return

                prompts = _extract_prompts(payload)
                if not prompts:
                    self._write_json(400, {"error": "no prompts provided"})
                    return

                adapter_version = payload.get("adapter_version")
                if not adapter_version and isinstance(payload.get("lora_path"), str):
                    adapter_version = payload["lora_path"]
                try:
                    generated = server._generate_with_active_adapter(
                        prompts=prompts,
                        adapter_version=(
                            None if adapter_version is None else str(adapter_version)
                        ),
                    )
                except Exception as exc:
                    self._write_json(
                        500,
                        {"error": "generation_failed", "detail": str(exc)},
                    )
                    return

                if request_path == "/generate":
                    self._write_json(200, generated)
                    return

                response_payload = {
                    "text": generated[0]["text"] if generated else "",
                    "adapter_version": (
                        generated[0]["adapter_version"] if generated else None
                    ),
                    "choices": [
                        {"text": item["text"], "index": index}
                        for index, item in enumerate(generated)
                    ],
                    "count": len(generated),
                }
                self._write_json(200, response_payload)

            def do_GET(self) -> None:  # noqa: N802
                normalized = self.path.rstrip("/")
                if normalized in {"/health", "/health_generate"}:
                    self._write_json(200, {"status": "ok"})
                    return
                if normalized == "/get_server_info":
                    self._write_json(
                        200,
                        {
                            "model_path": self.server_version,
                            "served_model_name": server.config.hf_model_id,
                            "supports_lora": True,
                        },
                    )
                    return
                self._write_json(404, {"error": f"unknown endpoint: {self.path}"})

            def log_message(
                self,
                format: str,  # noqa: A002
                *args: object,
            ) -> None:
                # suppress default HTTP server noise in cluster logs
                del format, args
                return

            def _write_json(
                self,
                status: int,
                value: Any,
            ) -> None:
                body = json.dumps(value).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return _Handler

    def _generate_with_active_adapter(
        self,
        prompts: Sequence[str],
        adapter_version: str | None,
    ) -> list[dict[str, Any]]:
        active_manifest = self._registry.get_active(
            tenant_id=self.config.tenant_id,
            project_id=self.config.project_id,
            base_model_family=self.config.base_model_family,
        )
        if active_manifest is None:
            raise RuntimeError("no active adapter manifest available")

        if (
            adapter_version is not None
            and adapter_version != active_manifest.adapter_version
        ):
            raise RuntimeError(
                f"requested adapter {adapter_version} is not active "
                f"(active={active_manifest.adapter_version})"
            )

        with self._lock:
            learner = self._ensure_learner_loaded(
                active_manifest.adapter_version,
            )
            generation_learner = cast(Any, learner)
            rollout_choices = generation_learner.generate(
                list(prompts),
                adapter_version=active_manifest.adapter_version,
                iteration=0,
            )

        return [
            {
                "text": choice.action,
                "adapter_version": choice.adapter_version,
                "iteration": choice.iteration,
            }
            for choice in rollout_choices
        ]

    def _ensure_learner_loaded(self, active_version: str) -> LearnerProtocol:
        if self._learner is None:
            learner = self._learner_factory()
            self._learner = learner
        else:
            learner = self._learner

        if self._active_adapter_version != active_version:
            manifest = self._registry.get_adapter(
                tenant_id=self.config.tenant_id,
                project_id=self.config.project_id,
                base_model_family=self.config.base_model_family,
                adapter_version=active_version,
            )
            if manifest is None:
                raise RuntimeError(f"active adapter {active_version} manifest missing")

            raw_weights = self._artifact_store.read_weights(manifest)
            if not isinstance(raw_weights, dict):
                raise RuntimeError(
                    f"weights missing for active adapter {active_version}"
                )

            weights = raw_weights.get("weights")
            if not isinstance(weights, dict):
                raise RuntimeError(
                    f"malformed weights payload for active adapter {active_version}"
                )

            root = self._artifact_store.adapter_root_path(
                self.config.tenant_id,
                self.config.project_id,
                self.config.base_model_family,
                active_version,
            )
            learner.restore_state(weights, checkpoint_root=root)
            self._active_adapter_version = active_version

        return learner


def _extract_prompts(payload: dict[str, Any]) -> list[str]:
    if isinstance(payload.get("prompts"), list):
        prompts = payload["prompts"]
    elif isinstance(payload.get("text"), list):
        prompts = payload["text"]
    elif isinstance(payload.get("prompt"), str):
        prompts = [payload["prompt"]]
    elif isinstance(payload.get("text"), str):
        prompts = [payload["text"]]
    else:
        return []

    return [str(prompt) for prompt in prompts]


def _read_json_body(request: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(request.headers.get("Content-Length", "0"))
    if length <= 0:
        return {}
    raw = request.rfile.read(length)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON body: {exc}") from exc
    if isinstance(payload, dict):
        return payload
    raise TypeError("payload must be a JSON object")
