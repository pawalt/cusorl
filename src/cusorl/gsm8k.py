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
    dataset_name: str = "gsm8k",
    dataset_config: str | None = None,
) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "datasets package is required when dataset_path is not provided. "
            "Install with `uv add datasets` or pass --dataset-path."
        ) from exc

    if dataset_config is None:
        try:
            dataset = load_dataset(dataset_name, split=split)
        except ValueError as exc:
            # Some datasets require an explicit config. default to the common `main`.
            if "Config name is missing" in str(exc):
                dataset = load_dataset(dataset_name, "main", split=split)
            else:
                raise
    else:
        dataset = load_dataset(dataset_name, dataset_config, split=split)
    if max_examples is not None and max_examples < len(dataset):
        rng = Random(seed)
        indexes = rng.sample(range(len(dataset)), max_examples)
        return dataset.select(indexes)  # type: ignore[return-value]
    return list(dataset)


def _parse_remote_dataset_reference(dataset_path: str) -> tuple[str, str | None]:
    if not dataset_path.startswith("hf://datasets/"):
        raise ValueError("Expected dataset reference beginning with 'hf://datasets/'")

    body = dataset_path[len("hf://datasets/") :].strip("/")
    if "/" in body:
        dataset_id, *extra = body.split("/")
        dataset_id = dataset_id.strip()
        if not dataset_id:
            raise ValueError("Invalid remote dataset reference")
        dataset_id = f"{dataset_id}/{extra[0]}" if extra else dataset_id
        config = extra[1] if len(extra) > 1 else None
    else:
        raise ValueError("Remote dataset reference requires <org>/<name>, e.g. hf://datasets/openai/gsm8k")

    if not dataset_id:
        raise ValueError("Invalid remote dataset reference")
    return dataset_id, config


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
    elif isinstance(dataset_path, str) and dataset_path.startswith("hf://datasets/"):
        dataset_name, dataset_config = _parse_remote_dataset_reference(dataset_path)
        records = _load_remote_gsm8k_records(
            split=split,
            seed=seed,
            max_examples=max_examples,
            dataset_name=dataset_name,
            dataset_config=dataset_config,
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
