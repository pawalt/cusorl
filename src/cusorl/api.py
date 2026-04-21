"""Programmatic API for launching Monarch training runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cusorl.learning import HuggingFacePolicyLearner, SimplePolicyLearner
from cusorl.learning.interfaces import LearnerProtocol
from cusorl.monarch.models import LearningAlgorithm, RunResult, RunSpec
from cusorl.monarch.registry import AdapterRegistry
from cusorl.monarch.runner import ExperimentRunner, ExperimentRunnerConfig
from cusorl.platform.runtime import ExecutionRuntime, NoopExecutionRuntime
from cusorl.rewards import ConstantReward, KeywordReward, RewardFunction
from cusorl.serving import (
    LocalPolicyRolloutBackend,
    RolloutBackend,
    SglangRolloutBackend,
    ToyRolloutBackend,
)
from cusorl.storage import ModalArtifactStore

HF_DEFAULT_PROMPTS = (
    "Return only 'yes':",
    "Return only 'no':",
    "Answer with either yes or no.",
)
HF_DEFAULT_TARGET_ACTIONS = ("yes", "no")
HF_DEFAULT_REWARDS = {
    HF_DEFAULT_PROMPTS[0]: "yes",
    HF_DEFAULT_PROMPTS[1]: "no",
    HF_DEFAULT_PROMPTS[2]: "yes",
}
HF_DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "down_proj",
    "up_proj",
    "gate_proj",
)
SIMPLE_DEFAULT_PROMPTS = ("prompt-1", "prompt-2", "prompt-3")
SIMPLE_DEFAULT_TARGET_ACTIONS = ("good", "bad")
SIMPLE_DEFAULT_REWARDS = {
    "prompt-1": "good",
    "prompt-2": "good",
    "prompt-3": "bad",
}


def build_run_spec(
    *,
    tenant_id: str,
    project_id: str,
    base_model_family: str,
    base_checkpoint_hash: str,
    run_id: str,
    run_seed: int,
    algorithm: LearningAlgorithm | str,
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
    prompts: Sequence[str],
    target_actions: Sequence[str],
    episodes_per_iteration: int,
    max_iterations: int,
    learning_rate: float,
    promotion_threshold: float,
    algorithm_group_size: int,
    batch_size: int | None,
    resume: bool,
    rollout_group_key: str = "prompt",
    lora_target_modules: Sequence[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    adapter_version_prefix: str | None = None,
) -> RunSpec:
    """Build and validate a ``RunSpec`` from raw options."""
    normalized_prompts = tuple(prompts)
    if not normalized_prompts:
        raise ValueError("at least one prompt is required")
    normalized_actions = tuple(target_actions)
    if not normalized_actions:
        raise ValueError("at least one target action is required")

    normalized_algorithm = (
        algorithm
        if isinstance(algorithm, LearningAlgorithm)
        else LearningAlgorithm(algorithm)
    )
    return RunSpec(
        tenant_id=tenant_id,
        project_id=project_id,
        base_model_family=base_model_family,
        base_checkpoint_hash=base_checkpoint_hash,
        run_id=run_id,
        run_seed=run_seed,
        algorithm=normalized_algorithm,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        prompts=normalized_prompts,
        target_actions=normalized_actions,
        episodes_per_iteration=episodes_per_iteration,
        max_iterations=max_iterations,
        learning_rate=learning_rate,
        promotion_threshold=promotion_threshold,
        batch_size=batch_size,
        algorithm_group_size=algorithm_group_size,
        resume=resume,
        lora_target_modules=(
            tuple(lora_target_modules)
            if lora_target_modules is not None
            else HF_DEFAULT_TARGET_MODULES
        ),
        rollout_group_key=rollout_group_key,
        adapter_version_prefix=adapter_version_prefix,
        metadata=dict(metadata or {}),
    )


def build_learner(
    *,
    backend: str,
    run_seed: int,
    learning_rate: float,
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
    prompts: Sequence[str],
    target_actions: Sequence[str],
    hf_model_id: str = "hf-internal-testing/tiny-random-Qwen2ForCausalLM",
    hf_device: str = "auto",
    hf_max_sequence_length: int = 256,
    hf_generation_max_new_tokens: int = 16,
    hf_generation_temperature: float = 0.7,
    hf_generation_top_p: float = 0.95,
    hf_generation_batch_size: int = 4,
    hf_lora_target_modules: Sequence[str] = HF_DEFAULT_TARGET_MODULES,
) -> LearnerProtocol:
    """Build a learner instance from a backend selection."""
    backend_lower = backend.lower()
    if backend_lower == "simple":
        return SimplePolicyLearner(
            action_space=tuple(target_actions),
            learning_rate=learning_rate,
            random_seed=run_seed,
        )

    if backend_lower == "hf":
        return HuggingFacePolicyLearner(
            model_id=hf_model_id,
            device=hf_device,
            random_seed=run_seed,
            learning_rate=learning_rate,
            max_sequence_length=hf_max_sequence_length,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target_modules=tuple(hf_lora_target_modules),
            generation_max_new_tokens=hf_generation_max_new_tokens,
            generation_temperature=hf_generation_temperature,
            generation_top_p=hf_generation_top_p,
            generation_batch_size=hf_generation_batch_size,
            grad_clip=1.0,
        )

    raise ValueError(f"Unsupported backend: {backend}")


def build_rollout_backend(
    *,
    rollout_backend: str | None,
    learner_backend: str,
    learner: LearnerProtocol,
    sglang_endpoint: str | None = None,
    generation_config: Mapping[str, Any] | None = None,
) -> RolloutBackend:
    """Build rollout transport from requested mode."""
    learner_backend_lower = learner_backend.lower()
    if rollout_backend is None:
        rollout_backend_lower = "sglang" if learner_backend_lower == "hf" else "local"
    else:
        rollout_backend_lower = rollout_backend.lower()

    if rollout_backend_lower == "local":
        if learner_backend_lower == "simple":
            return ToyRolloutBackend(learner=learner)
        if learner_backend_lower == "hf":
            return LocalPolicyRolloutBackend(learner=learner)
        raise ValueError(
            f"Unsupported learner backend for local rollout: {learner_backend}"
        )

    if rollout_backend_lower == "sglang":
        if sglang_endpoint is None:
            raise ValueError("sglang rollout requires sglang_endpoint")
        return SglangRolloutBackend(
            endpoint_url=sglang_endpoint,
            generation_config=dict(generation_config or {}),
        )

    raise ValueError(f"Unsupported rollout backend: {rollout_backend_lower}")


def build_reward_function(
    *,
    backend: str,
    prompts: Sequence[str],
    target_actions: Sequence[str],
) -> RewardFunction:
    """Build deterministic default reward functions for quick local launches."""
    backend_lower = backend.lower()
    if backend_lower == "hf":
        return KeywordReward(expectations=dict(HF_DEFAULT_REWARDS), default=0.0)

    if backend_lower == "simple":
        if target_actions:
            return KeywordReward(
                expectations={prompt: target_actions[0] for prompt in prompts},
                default=0.0,
            )
        return KeywordReward(expectations=dict(SIMPLE_DEFAULT_REWARDS), default=0.0)

    raise ValueError(f"Unsupported backend: {backend}")


@dataclass
class TrainingOptions:
    """High-level knobs for library-style invocation."""

    tenant_id: str = "demo-tenant"
    project_id: str = "demo-project"
    base_model_family: str = "glm47"
    base_checkpoint_hash: str = "sha256:demo"
    run_id: str = "local-demo"
    run_seed: int = 1
    algorithm: str = LearningAlgorithm.GRPO.value
    lora_rank: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    episodes_per_iteration: int = 3
    max_iterations: int = 4
    learning_rate: float = 2e-4
    promotion_threshold: float = 0.0
    batch_size: int | None = None
    algorithm_group_size: int = 1
    adapter_version_prefix: str | None = None
    rollout_group_key: str = "prompt"
    resume: bool = True
    workspace_root: str | Path = "/tmp/cusorl"
    metadata: Mapping[str, Any] | None = None
    backend: str = "simple"
    rollout_backend: str | None = None
    hf_model_id: str = "hf-internal-testing/tiny-random-Qwen2ForCausalLM"
    hf_device: str = "auto"
    hf_max_sequence_length: int = 64
    hf_generation_max_new_tokens: int = 16
    hf_generation_temperature: float = 0.7
    hf_generation_top_p: float = 0.95
    hf_generation_batch_size: int = 4
    hf_lora_target_modules: Sequence[str] = HF_DEFAULT_TARGET_MODULES
    rollout_sglang_endpoint: str | None = None
    prompts: Sequence[str] | None = None
    target_actions: Sequence[str] | None = None


def run_training(
    *,
    options: TrainingOptions | None = None,
    run_spec: RunSpec | None = None,
    learner: LearnerProtocol | None = None,
    rollout_backend_impl: RolloutBackend | None = None,
    reward_function: RewardFunction | None = None,
    artifact_store: ModalArtifactStore | None = None,
    registry: AdapterRegistry | None = None,
    modal_runtime: ExecutionRuntime | None = None,
) -> RunResult:
    """Launch one full training run from Python.

    If ``run_spec`` is omitted, it is built from ``options``.
    If ``run_spec`` is provided, caller must provide learner and rollout
    components explicitly.
    """
    if run_spec is None:
        options = options or TrainingOptions()
        run_spec = _build_spec_from_options(options)
    elif options is not None:
        raise ValueError("Pass either options or run_spec, not both.")

    using_options = run_spec is not None and options is not None
    if run_spec is None:
        # defensive guard; not reachable with the branch above.
        raise ValueError("Run spec is required")

    if using_options:
        assert options is not None
        if learner is None:
            learner = _build_default_learner(run_spec=run_spec, options=options)
        if rollout_backend_impl is None:
                rollout_backend_impl = build_rollout_backend(
                rollout_backend=options.rollout_backend,
                learner_backend=options.backend,
                learner=learner,
                sglang_endpoint=options.rollout_sglang_endpoint,
                generation_config={
                    "max_new_tokens": options.hf_generation_max_new_tokens
                },
            )
        if reward_function is None:
            reward_function = build_reward_function(
                backend=options.backend,
                prompts=run_spec.prompts,
                target_actions=run_spec.target_actions,
            )
    else:
        if learner is None:
            raise ValueError(
                "When run_spec is provided, pass an explicit learner instance."
            )
        if rollout_backend_impl is None:
            raise ValueError(
                "When run_spec is provided, pass an explicit rollout backend."
            )
        if reward_function is None:
            reward_function = ConstantReward(0.0)

    if artifact_store is None:
        if options is not None:
            workspace_root = Path(options.workspace_root)
        else:
            workspace_root = Path("/tmp/cusorl")
        artifact_store = ModalArtifactStore(workspace_root)

    if registry is None:
        registry = AdapterRegistry(artifact_store)
    if modal_runtime is None:
        modal_runtime = NoopExecutionRuntime()

    config = ExperimentRunnerConfig(
        rollout_backend=rollout_backend_impl,
        reward_function=reward_function,
        learner=learner,
        registry=registry,
        artifact_store=artifact_store,
        modal_runtime=modal_runtime,
    )
    runner = ExperimentRunner(config)
    return runner.run(run_spec)


def _build_spec_from_options(options: TrainingOptions) -> RunSpec:
    base_checkpoint_hash = options.base_checkpoint_hash
    if (
        options.backend == "hf"
        and base_checkpoint_hash in {"sha256:demo", "sha256:base"}
    ):
        base_checkpoint_hash = f"hf:{options.hf_model_id}"
    prompts = tuple(options.prompts) if options.prompts is not None else (
        HF_DEFAULT_PROMPTS
        if options.backend == "hf"
        else SIMPLE_DEFAULT_PROMPTS
    )
    target_actions = (
        tuple(options.target_actions)
        if options.target_actions is not None
        else (
            HF_DEFAULT_TARGET_ACTIONS
            if options.backend == "hf"
            else SIMPLE_DEFAULT_TARGET_ACTIONS
        )
    )
    return build_run_spec(
        tenant_id=options.tenant_id,
        project_id=options.project_id,
        base_model_family=options.base_model_family,
        base_checkpoint_hash=base_checkpoint_hash,
        run_id=options.run_id,
        run_seed=options.run_seed,
        algorithm=options.algorithm,
        lora_rank=options.lora_rank,
        lora_alpha=options.lora_alpha,
        lora_dropout=options.lora_dropout,
        prompts=prompts,
        target_actions=target_actions,
        episodes_per_iteration=options.episodes_per_iteration,
        max_iterations=options.max_iterations,
        learning_rate=options.learning_rate,
        promotion_threshold=options.promotion_threshold,
        algorithm_group_size=options.algorithm_group_size,
        batch_size=options.batch_size,
        resume=options.resume,
        rollout_group_key=options.rollout_group_key,
        lora_target_modules=(
            tuple(options.hf_lora_target_modules)
            if options.backend == "hf"
            else ("qkv",)
        ),
        metadata=dict(options.metadata or {}),
        adapter_version_prefix=options.adapter_version_prefix,
    )


def _build_default_learner(
    *,
    run_spec: RunSpec,
    options: TrainingOptions,
) -> LearnerProtocol:
    return build_learner(
        backend=options.backend,
        run_seed=run_spec.run_seed,
        learning_rate=run_spec.learning_rate,
        lora_rank=run_spec.lora_rank,
        lora_alpha=run_spec.lora_alpha,
        lora_dropout=run_spec.lora_dropout,
        prompts=run_spec.prompts,
        target_actions=run_spec.target_actions,
        hf_model_id=options.hf_model_id,
        hf_device=options.hf_device,
        hf_max_sequence_length=options.hf_max_sequence_length,
        hf_generation_max_new_tokens=options.hf_generation_max_new_tokens,
        hf_generation_temperature=options.hf_generation_temperature,
        hf_generation_top_p=options.hf_generation_top_p,
        hf_generation_batch_size=options.hf_generation_batch_size,
        hf_lora_target_modules=options.hf_lora_target_modules,
    )
