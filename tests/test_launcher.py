"""Tests for the host-side training launcher contracts."""

from pathlib import Path

from cusorl import TrainingLaunchPlan
from cusorl.launcher import run_training_plan


def test_launch_plan_from_mapping_normalizes_sequences() -> None:
    payload = {
        "tenant_id": "tenant-a",
        "project_id": "project-b",
        "base_model_family": "qwen2.5",
        "base_checkpoint_hash": "sha256:qwen2.5",
        "run_id": "from-mapping",
        "hf_lora_target_modules": ["qkv", "o_proj"],
        "prompts": ["prompt-a", "prompt-b"],
        "target_actions": ["yes", "no"],
    }

    plan = TrainingLaunchPlan.from_mapping(payload)

    assert isinstance(plan.hf_lora_target_modules, tuple)
    assert plan.hf_lora_target_modules == ("qkv", "o_proj")
    assert isinstance(plan.prompts, tuple)
    assert plan.prompts == ("prompt-a", "prompt-b")
    assert plan.target_actions == ("yes", "no")


def test_run_training_plan_executes_simple_backend(tmp_path: Path) -> None:
    payload = {
        "tenant_id": "tenant-a",
        "project_id": "project-b",
        "base_model_family": "glm47",
        "base_checkpoint_hash": "sha256:demo",
        "run_id": "simple-launch",
        "backend": "simple",
        "rollout_backend": "local",
        "episodes_per_iteration": 1,
        "max_iterations": 1,
        "workspace_root": str(tmp_path / "workspace"),
    }

    result = run_training_plan(payload)

    assert result.run_id == "simple-launch"
    assert result.iterations == 1
