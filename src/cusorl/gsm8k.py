"""Utilities for building GSM8K-like numeric reward tasks."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from random import Random
from typing import Any

_MARKER_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)")
_FLOAT_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")


def format_gsm8k_prompt(question: str) -> str:
    """Build a strict final-answer task prompt for number extraction."""
    return (
        "Solve the following arithmetic and reasoning problem.\n"
        "Provide concise steps, and finish with one final answer line.\n"
        "The final answer must be numeric only and use the exact format:\n"
        "#### <number>\n\n"
        f"Problem: {question}"
    )


def parse_gsm8k_reference(answer: str) -> str | None:
    """Extract a normalized numeric target from a GSM8K-style answer string."""
    match = _MARKER_RE.findall(answer)
    source = match[-1] if match else None
    if source is None:
        values = _FLOAT_RE.findall(answer)
        if not values:
            return None
        source = values[-1]
    else:
        source = match[-1]
    try:
        reference = float(source.replace(",", ""))
    except ValueError:
        return None
    # Keep textual format stable for display and deterministic payloads.
    if float(reference).is_integer():
        return str(int(reference))
    return str(reference)


def _coerce_jsonl_or_json_records(raw: Any) -> Sequence[Mapping[str, Any]]:
    if not isinstance(raw, list):
        return []
    return raw


def _read_local_gsm8k_records(dataset_path: Path) -> list[dict[str, Any]]:
    content = dataset_path.read_text(encoding="utf-8")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        payload = [
            json.loads(line)
            for line in content.splitlines()
            if line.strip()
        ]
    return list(_coerce_jsonl_or_json_records(payload))


def _load_remote_gsm8k_records(
    *,
    split: str,
    seed: int,
    max_examples: int | None,
) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "datasets package is required when dataset_path is not provided. "
            "Install with `uv add datasets` or pass --dataset-path."
        ) from exc

    dataset = load_dataset("gsm8k", "main", split=split)
    if max_examples is not None and max_examples < len(dataset):
        rng = Random(seed)
        indexes = rng.sample(range(len(dataset)), max_examples)
        return dataset.select(indexes)  # type: ignore[return-value]
    return list(dataset)


def build_gsm8k_task_bundle(
    *,
    max_examples: int | None = None,
    split: str = "train",
    seed: int = 0,
    dataset_path: str | Path | None = None,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    dict[str, str],
]:
    """Return prompts, placeholder target actions, and prompt->expected maps."""
    records: list[dict[str, Any]]
    if dataset_path is None:
        records = _load_remote_gsm8k_records(
            split=split,
            seed=seed,
            max_examples=max_examples,
        )
    else:
        records = _read_local_gsm8k_records(Path(dataset_path))

    prompts: list[str] = []
    targets: dict[str, str] = {}
    normalized: list[tuple[str, str]] = []
    for row in records:
        question = str(row.get("question", "")).strip()
        answer = str(row.get("answer", "")).strip()
        if not question or not answer:
            continue
        normalized_answer = parse_gsm8k_reference(answer)
        if normalized_answer is None:
            continue
        prompt = format_gsm8k_prompt(question)
        normalized.append((prompt, normalized_answer))

    if max_examples is not None:
        normalized = normalized[:max_examples]

    if not normalized:
        raise ValueError("No parseable GSM8K records were found.")

    for prompt, target in normalized:
        prompts.append(prompt)
        targets[prompt] = target
    target_actions = tuple("0" for _ in prompts)
    return tuple(prompts), target_actions, targets
