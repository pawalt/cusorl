"""Tests for GSM8K task helpers."""

from __future__ import annotations

from pathlib import Path

from cusorl.gsm8k import (
    _parse_remote_dataset_reference,
    build_gsm8k_task_bundle,
    parse_gsm8k_reference,
)


def test_parse_gsm8k_reference_prefers_marker_and_normalizes_commas() -> None:
    assert parse_gsm8k_reference("Let's calculate: 4 and 5") == "5"
    assert parse_gsm8k_reference("... #### 4") == "4"
    assert parse_gsm8k_reference("The answer is 1,234") == "1234"
    assert parse_gsm8k_reference("No number here") is None


def test_build_gsm8k_task_bundle_from_local_json(tmp_path: Path) -> None:
    dataset_path = tmp_path / "gsm8k_sample.json"
    dataset_path.write_text(
        "["
        '{"question": "If 2+2?", "answer": "#### 4"},'
        '{"question": "What is 10-3?", "answer": "The answer is 7"}'
        "]",
        encoding="utf-8",
    )

    prompts, target_actions, targets = build_gsm8k_task_bundle(
        max_examples=2,
        dataset_path=dataset_path,
        split="train",
    )

    assert len(prompts) == 2
    assert len(target_actions) == 2
    assert set(targets.values()) == {"4", "7"}
    assert all(
        prompt.startswith("Solve the following arithmetic")
        for prompt in prompts
    )
    assert list(target_actions) == ["0", "0"]


def test_parse_remote_dataset_reference() -> None:
    assert _parse_remote_dataset_reference("hf://datasets/openai/gsm8k") == (
        "openai/gsm8k",
        None,
    )
    assert _parse_remote_dataset_reference("hf://datasets/openai/gsm8k/main") == (
        "openai/gsm8k",
        "main",
    )
