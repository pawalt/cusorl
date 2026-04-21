"""Core training run executor for Monarch orchestration."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from cusorl.learning.interfaces import LearnerProtocol
from cusorl.learning.trajectory import RolloutEpisode
from cusorl.monarch.models import (
    LearningAlgorithm,
    RunCheckpoint,
    RunIterationMetric,
    RunResult,
    RunSpec,
    RunState,
)
from cusorl.monarch.registry import AdapterRegistry
from cusorl.platform.runtime import ExecutionRuntime
from cusorl.rewards import RewardFunction
from cusorl.schemas import (
    AdapterArtifact,
    AdapterLifecycleState,
    AdapterManifest,
    LoraConfig,
)
from cusorl.serving import RolloutBackend
from cusorl.storage import ModalArtifactStore


@dataclass
class ExperimentRunnerConfig:
    """Injected dependencies for a training run."""

    rollout_backend: RolloutBackend
    reward_function: RewardFunction
    learner: LearnerProtocol
    registry: AdapterRegistry
    artifact_store: ModalArtifactStore
    modal_runtime: ExecutionRuntime


class ExperimentRunner:
    """Execute one end-to-end run loop for a tenant/project."""

    def __init__(self, config: ExperimentRunnerConfig) -> None:
        self.config = config

    def run(self, spec: RunSpec) -> RunResult:
        run_id = spec.run_id or uuid4().hex[:12]
        adapter_family = spec.base_model_family
        self.config.learner.set_learning_rate(spec.learning_rate)
        self.config.learner.set_seed(spec.run_seed)

        current, start_iteration, best_reward = self._get_or_resume(spec, run_id)
        active_version = current.adapter_version
        metrics: list[RunIterationMetric] = []
        algorithm = spec.algorithm
        should_repeat = algorithm != LearningAlgorithm.BASIC
        group_size = spec.algorithm_group_size if should_repeat else 1

        if start_iteration > spec.max_iterations:
            return RunResult(
                run_id=run_id,
                state=RunState.COMPLETED,
                iterations=0,
                active_adapter_version=active_version,
                metrics=[],
            )

        for iteration in range(start_iteration, spec.max_iterations + 1):
            prompt_batch = tuple(
                self._make_prompt_batch(
                    prompts=spec.prompts,
                    batch_size=spec.get_batch_size(),
                    group_size=group_size,
                    should_repeat=should_repeat,
                )
            )
            rollout = self.config.rollout_backend.generate(
                prompts=prompt_batch,
                adapter_version=active_version,
                iteration=iteration,
            )
            episodes: list[RolloutEpisode] = []
            for choice in rollout:
                reward = self.config.reward_function.score(
                    choice.prompt,
                    choice.action,
                    {
                        "run_id": run_id,
                        "iteration": iteration,
                        "adapter_version": active_version,
                    },
                )
                group_id = (
                    choice.prompt if algorithm != LearningAlgorithm.BASIC else None
                )
                episodes.append(
                    RolloutEpisode(
                        prompt=choice.prompt,
                        action=choice.action,
                        action_index=choice.action_index,
                        probabilities=choice.probabilities,
                        reward=reward,
                        adapter_version=active_version,
                        iteration=iteration,
                        group_id=group_id,
                    )
                )

            train_metrics = self.config.learner.train_step(
                episodes=episodes,
                algorithm=algorithm,
                metadata={"group_key": spec.rollout_group_key},
            )
            next_version = self._next_adapter_version(spec, run_id, iteration)
            candidate_manifest = self._build_manifest(
                spec=spec,
                run_id=run_id,
                adapter_version=next_version,
                parent_version=active_version,
                training_state=AdapterLifecycleState.CANDIDATE,
            )
            self.config.artifact_store.write_weights(
                candidate_manifest,
                self.config.learner.serialize_state(
                    checkpoint_root=self._learner_checkpoint_root(
                        spec=spec,
                        adapter_version=next_version,
                    )
                ),
            )
            self.config.registry.register(candidate_manifest)

            should_promote = train_metrics["mean_reward"] >= spec.promotion_threshold
            if should_promote:
                active = self.config.registry.get_active(
                    tenant_id=spec.tenant_id,
                    project_id=spec.project_id,
                    base_model_family=adapter_family,
                )
                if (
                    active is not None
                    and active.adapter_version != next_version
                ):
                    self.config.registry.transition(
                        tenant_id=spec.tenant_id,
                        project_id=spec.project_id,
                        base_model_family=adapter_family,
                        adapter_version=active.adapter_version,
                        new_state=AdapterLifecycleState.ARCHIVED,
                    )
                candidate_manifest = self.config.registry.transition(
                    tenant_id=spec.tenant_id,
                    project_id=spec.project_id,
                    base_model_family=adapter_family,
                    adapter_version=next_version,
                    new_state=AdapterLifecycleState.ACTIVE,
                )
                active_version = candidate_manifest.adapter_version
                self._refresh_adapter_runtime(
                    spec=spec,
                    manifest=candidate_manifest,
                )

            if train_metrics["mean_reward"] > best_reward:
                best_reward = train_metrics["mean_reward"]

            metric_record = {
                "iteration": iteration,
                "run_id": run_id,
                "tenant_id": spec.tenant_id,
                "project_id": spec.project_id,
                "base_model_family": spec.base_model_family,
                "active_adapter_version": active_version,
                "candidate_adapter_version": next_version,
                "mean_reward": train_metrics["mean_reward"],
                "loss": train_metrics["loss"],
                "sample_count": train_metrics["sample_count"],
                "promoted": bool(should_promote),
                "best_reward": best_reward,
                "algorithm": algorithm.value,
            }
            self.config.modal_runtime.publish_metrics(
                run_id=run_id,
                metrics=metric_record,
            )
            self.config.artifact_store.append_run_metric(
                tenant_id=spec.tenant_id,
                project_id=spec.project_id,
                run_id=run_id,
                payload=metric_record,
            )
            metrics.append(
                RunIterationMetric(
                    iteration=iteration,
                    mean_reward=train_metrics["mean_reward"],
                    loss=train_metrics["loss"],
                    adapter_version=active_version,
                    sample_count=train_metrics["sample_count"],
                    promoted=bool(should_promote),
                )
            )
            self._write_checkpoint(
                spec=spec,
                run_id=run_id,
                active_adapter_version=active_version,
                iterations_completed=iteration,
                best_reward=best_reward,
                next_iteration=iteration + 1,
            )

        return RunResult(
            run_id=run_id,
            state=RunState.COMPLETED,
            iterations=len(metrics),
            active_adapter_version=active_version,
            metrics=metrics,
        )

    def _get_or_resume(
        self,
        spec: RunSpec,
        run_id: str,
    ) -> tuple[AdapterManifest, int, float]:
        if not spec.resume:
            return self._get_active_or_seed(spec, run_id), 1, float("-inf")

        checkpoint = self.config.artifact_store.read_run_checkpoint(
            tenant_id=spec.tenant_id,
            project_id=spec.project_id,
            run_id=run_id,
        )
        if checkpoint is None:
            active = self.config.registry.get_active(
                tenant_id=spec.tenant_id,
                project_id=spec.project_id,
                base_model_family=spec.base_model_family,
            )
            if (
                active is not None
                and active.training_run_id == run_id
            ):
                self._restore_learner_from_manifest(spec=spec, manifest=active)
                self._refresh_adapter_runtime(spec=spec, manifest=active)
                next_iteration = self._infer_next_iteration_from_manifest(
                    active.adapter_version,
                    run_id,
                )
                return active, next_iteration, float("-inf")
            return self._get_active_or_seed(spec, run_id), 1, float("-inf")

        manifest = self.config.registry.get_adapter(
            tenant_id=spec.tenant_id,
            project_id=spec.project_id,
            base_model_family=spec.base_model_family,
            adapter_version=checkpoint.active_adapter_version,
        )
        if manifest is None:
            raise ValueError(
                "Resumed run references missing active adapter"
            )
        if manifest.base_model_family != spec.base_model_family:
            raise ValueError("Resumed run base model family mismatch")
        if manifest.base_checkpoint_hash != spec.base_checkpoint_hash:
            raise ValueError("Resumed run base checkpoint mismatch")
        if manifest.lora.rank != spec.lora_rank:
            raise ValueError("Resumed run LoRA rank mismatch")
        if manifest.lora.alpha != spec.lora_alpha:
            raise ValueError("Resumed run LoRA alpha mismatch")
        if manifest.lora.dropout != spec.lora_dropout:
            raise ValueError("Resumed run LoRA dropout mismatch")
        if manifest.state != AdapterLifecycleState.ACTIVE:
            raise ValueError("Resumed run references non-active adapter")
        if checkpoint.algorithm != spec.algorithm:
            raise ValueError("Resumed run algorithm mismatch")
        if checkpoint.run_seed != spec.run_seed:
            raise ValueError("Resumed run seed mismatch")
        if manifest.training_run_id is not None and manifest.training_run_id != run_id:
            raise ValueError("Resumed run references a different run id")

        self._restore_learner_from_manifest(spec=spec, manifest=manifest)
        self._refresh_adapter_runtime(spec=spec, manifest=manifest)
        return manifest, checkpoint.next_iteration, checkpoint.best_reward

    def _next_adapter_version(
        self,
        spec: RunSpec,
        run_id: str,
        iteration: int,
    ) -> str:
        prefix = spec.adapter_version_prefix or f"{run_id}"
        return f"{prefix}-iter{iteration:03d}"

    def _get_active_or_seed(self, spec: RunSpec, run_id: str) -> AdapterManifest:
        existing = self.config.registry.get_active(
            tenant_id=spec.tenant_id,
            project_id=spec.project_id,
            base_model_family=spec.base_model_family,
        )
        if existing is not None:
            try:
                self._validate_manifest_compatibility(spec=spec, manifest=existing)
                self._restore_learner_from_manifest(spec=spec, manifest=existing)
                self._refresh_adapter_runtime(spec=spec, manifest=existing)
                return existing
            except ValueError:
                pass

        base_adapter_version = f"{run_id}-seed"
        seed_manifest = self._build_manifest(
            spec=spec,
            run_id=run_id,
            adapter_version=base_adapter_version,
            parent_version=None,
            training_state=AdapterLifecycleState.ACTIVE,
        )
        seed_root = self._learner_checkpoint_root(
            spec=spec,
            adapter_version=base_adapter_version,
        )
        self.config.artifact_store.write_weights(
            seed_manifest,
            self.config.learner.serialize_state(checkpoint_root=seed_root),
        )
        self.config.registry.register(seed_manifest)
        self._refresh_adapter_runtime(spec=spec, manifest=seed_manifest)
        return seed_manifest

    def _refresh_adapter_runtime(
        self,
        *,
        spec: RunSpec,
        manifest: AdapterManifest,
    ) -> None:
        try:
            self.config.modal_runtime.refresh_adapter(manifest)
        except RuntimeError as error:
            if "adapter directory" not in str(error).lower():
                raise

            checkpoint_root = self._learner_checkpoint_root(
                spec=spec,
                adapter_version=manifest.adapter_version,
            )
            self.config.artifact_store.write_weights(
                manifest,
                self.config.learner.serialize_state(
                    checkpoint_root=checkpoint_root,
                ),
            )
            self.config.modal_runtime.refresh_adapter(manifest)

    @staticmethod
    def _validate_manifest_compatibility(
        *,
        spec: RunSpec,
        manifest: AdapterManifest,
    ) -> None:
        if manifest.base_model_family != spec.base_model_family:
            raise ValueError("Active adapter base model family mismatch")
        if manifest.base_checkpoint_hash != spec.base_checkpoint_hash:
            raise ValueError("Active adapter base checkpoint mismatch")
        if manifest.lora.rank != spec.lora_rank:
            raise ValueError("Active adapter LoRA rank mismatch")
        if manifest.lora.alpha != spec.lora_alpha:
            raise ValueError("Active adapter LoRA alpha mismatch")
        if manifest.lora.dropout != spec.lora_dropout:
            raise ValueError("Active adapter LoRA dropout mismatch")
        if tuple(manifest.lora.target_modules) != tuple(spec.lora_target_modules):
            raise ValueError("Active adapter LoRA target module mismatch")
        if manifest.state != AdapterLifecycleState.ACTIVE:
            raise ValueError("Active adapter is not active")

    def _restore_learner_from_manifest(
        self,
        spec: RunSpec,
        manifest: AdapterManifest,
    ) -> None:
        saved_state = self.config.artifact_store.read_weights(manifest)
        if not isinstance(saved_state, dict):
            raise ValueError("Stored learner checkpoint is missing or invalid.")
        weights = saved_state.get("weights")
        if not isinstance(weights, dict):
            raise ValueError("Stored learner checkpoint is missing weight payload.")

        expected_format = getattr(type(self.config.learner), "STATE_FORMAT", None)
        saved_format = weights.get("format")
        if (
            isinstance(expected_format, str)
            and isinstance(saved_format, str)
            and saved_format != expected_format
        ):
            raise ValueError(
                f"Checkpoint learner format '{saved_format}' is incompatible with "
                f"learner '{expected_format}'."
            )

        self.config.learner.restore_state(
            weights,
            checkpoint_root=self._learner_checkpoint_root(
                spec=spec,
                adapter_version=manifest.adapter_version,
            ),
        )

    def _build_manifest(
        self,
        spec: RunSpec,
        run_id: str,
        adapter_version: str,
        parent_version: str | None,
        training_state: AdapterLifecycleState,
    ) -> AdapterManifest:
        return AdapterManifest(
            tenant_id=spec.tenant_id,
            project_id=spec.project_id,
            adapter_version=adapter_version,
            parent_version=parent_version,
            base_model_family=spec.base_model_family,
            base_checkpoint_hash=spec.base_checkpoint_hash,
            state=training_state,
            backend="megatron",
            serving_target="sglang",
            artifact=AdapterArtifact(
                volume_name="rl-artifacts",
                volume_path="/".join(
                    [
                        "tenants",
                        spec.tenant_id,
                        "projects",
                        spec.project_id,
                        "base-models",
                        spec.base_model_family,
                        "adapters",
                        adapter_version,
                    ]
                ),
                manifest_id=adapter_version,
            ),
            lora=LoraConfig(
                rank=spec.lora_rank,
                alpha=spec.lora_alpha,
                dropout=spec.lora_dropout,
                target_modules=spec.lora_target_modules,
            ),
            training_run_id=run_id,
        )

    def _write_checkpoint(
        self,
        spec: RunSpec,
        run_id: str,
        active_adapter_version: str,
        iterations_completed: int,
        best_reward: float,
        next_iteration: int,
    ) -> None:
        existing = self.config.artifact_store.read_run_checkpoint(
            tenant_id=spec.tenant_id,
            project_id=spec.project_id,
            run_id=run_id,
        )
        checkpoint = RunCheckpoint(
            run_id=run_id,
            tenant_id=spec.tenant_id,
            project_id=spec.project_id,
            base_model_family=spec.base_model_family,
            base_checkpoint_hash=spec.base_checkpoint_hash,
            algorithm=spec.algorithm,
            run_seed=spec.run_seed,
            lora_rank=spec.lora_rank,
            lora_alpha=spec.lora_alpha,
            lora_dropout=spec.lora_dropout,
            iterations_target=spec.max_iterations,
            iterations_completed=iterations_completed,
            next_iteration=next_iteration,
            active_adapter_version=active_adapter_version,
            best_reward=best_reward,
            created_at=existing.created_at if existing else None,
        )
        self.config.artifact_store.write_run_checkpoint(checkpoint)

    def _learner_checkpoint_root(
        self,
        spec: RunSpec,
        adapter_version: str,
    ) -> Path:
        return self.config.artifact_store.adapter_root_path(
            spec.tenant_id,
            spec.project_id,
            spec.base_model_family,
            adapter_version,
        )

    @staticmethod
    def _infer_next_iteration_from_manifest(
        adapter_version: str,
        run_id: str,
    ) -> int:
        if adapter_version == f"{run_id}-seed":
            return 1
        match = re.search(r"-iter(\d+)$", adapter_version)
        if match is None:
            return 1
        return int(match.group(1)) + 1

    @staticmethod
    def _make_prompt_batch(
        prompts: tuple[str, ...],
        batch_size: int,
        group_size: int,
        should_repeat: bool,
    ) -> list[str]:
        if not prompts:
            prompts = ("hello",)

        if should_repeat:
            group_size = max(1, group_size)
        else:
            group_size = 1

        prompt_cycle = itertools.cycle(prompts)
        batch: list[str] = []

        while len(batch) < batch_size:
            batch.extend(next(prompt_cycle) for _ in range(group_size))
        return batch[:batch_size]
