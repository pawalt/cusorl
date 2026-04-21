"""Hugging Face + PEFT learner backend."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from cusorl.learning.trajectory import RolloutChoice, RolloutEpisode
from cusorl.monarch.models import LearningAlgorithm


@dataclass
class HuggingFacePolicyLearner:
    """LoRA-only learner for Hugging Face causal LM checkpoints."""

    model_id: str
    device: str = "auto"
    random_seed: int = 7
    learning_rate: float = 5e-5
    max_sequence_length: int = 256
    STATE_FORMAT = "huggingface_lora_v1"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "down_proj",
        "up_proj",
        "gate_proj",
    )
    action_separation: str = "\n"
    generation_max_new_tokens: int = 16
    generation_temperature: float = 0.7
    generation_top_p: float = 0.95
    generation_batch_size: int = 4
    grad_clip: float = 1.0

    def __post_init__(self) -> None:
        print(f"[learner] init model_id={self.model_id}", flush=True)
        print(f"[learner] random_seed={self.random_seed}", flush=True)
        print(
            "[learner] lora="
            f"{{'rank': {self.lora_rank}, 'alpha': {self.lora_alpha}, "
            f"'dropout': {self.lora_dropout}}}",
            flush=True,
        )

        self._load_dependencies()
        print("[learner] optional ML dependencies available", flush=True)
        modules = self._load_modules()
        self._torch = modules["torch"]
        self._functional = modules["torch_functional"]
        self._AutoModelForCausalLM = modules["AutoModelForCausalLM"]
        self._AutoTokenizer = modules["AutoTokenizer"]
        self._LoraConfig = modules["LoraConfig"]
        self._TaskType = modules["TaskType"]
        self._get_peft_model = modules["get_peft_model"]

        print("[learner] loading tokenizer...", flush=True)
        self.tokenizer = self._AutoTokenizer.from_pretrained(self.model_id)
        self._ensure_tokenizer_tokens()
        print("[learner] tokenizer loaded", flush=True)

        self._device = self._resolve_device(self.device)
        print(f"[learner] resolved device={self._device}", flush=True)
        print("[learner] loading base model...", flush=True)
        base_model = self._AutoModelForCausalLM.from_pretrained(self.model_id)
        print("[learner] base model loaded", flush=True)
        base_model.to(self._device)
        print("[learner] applying LoRA...", flush=True)
        self.model = self._get_peft_model(
            base_model,
            self._LoraConfig(
                r=self.lora_rank,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                target_modules=list(self.lora_target_modules),
                task_type=self._TaskType.CAUSAL_LM,
                bias="none",
            ),
        )
        self.model.to(self._device)
        self._set_trainable_only_lora()
        self._seed_everything(self.random_seed)
        print("[learner] LoRA trainable setup complete", flush=True)

        trainable_params = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        self._optimizer = self._torch.optim.AdamW(
            trainable_params,
            lr=self.learning_rate,
        )
        self._running_baseline = 0.0

    @staticmethod
    def _load_dependencies() -> None:
        try:
            __import__("torch")
            __import__("transformers")
            __import__("peft")
        except ImportError as exc:
            raise RuntimeError(
                "Missing optional dependencies. Install with: "
                "`uv pip install cusorl[ml]`."
            ) from exc

    @staticmethod
    def _load_modules() -> dict[str, Any]:
        import peft.import_utils as peft_import_utils
        import peft.tuners.lora.torchao as peft_torchao
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from torch.nn import functional as torch_functional
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Some serving-oriented images pull in torchao versions that PEFT rejects.
        # CUSoRL does not rely on torchao-backed LoRA layers, so disable that path.
        peft_import_utils.is_torchao_available = lambda: False
        peft_torchao.is_torchao_available = lambda: False

        return {
            "torch": torch,
            "torch_functional": torch_functional,
            "AutoModelForCausalLM": AutoModelForCausalLM,
            "AutoTokenizer": AutoTokenizer,
            "LoraConfig": LoraConfig,
            "TaskType": TaskType,
            "get_peft_model": get_peft_model,
        }

    def set_learning_rate(self, learning_rate: float) -> None:
        self.learning_rate = float(learning_rate)
        for param_group in self._optimizer.param_groups:
            param_group["lr"] = self.learning_rate

    def set_seed(self, seed: int) -> None:
        self.random_seed = int(seed)
        self._seed_everything(self.random_seed)

    def train_step(
        self,
        episodes: list[RolloutEpisode],
        algorithm: LearningAlgorithm = LearningAlgorithm.BASIC,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        if not episodes:
            return {"mean_reward": 0.0, "loss": 0.0, "sample_count": 0}

        if metadata is None:
            metadata = {}

        prompt_key = metadata.get("group_key", "prompt")
        encoded = [
            self._build_input_tensors(episode.prompt, episode.action)
            for episode in episodes
        ]
        prompt_lengths = [metadata_item["prompt_len"] for metadata_item in encoded]
        batch_input = self._pad(
            [metadata_item["input_ids"] for metadata_item in encoded],
            fill_value=self.tokenizer.pad_token_id or 0,
        ).to(self._device)
        batch_attention = self._pad(
            [metadata_item["attention_mask"] for metadata_item in encoded],
            fill_value=0,
        ).to(self._device)

        labels = batch_input.clone()
        if self.tokenizer.pad_token_id is not None:
            labels[labels == self.tokenizer.pad_token_id] = -100
        for index, prompt_len in enumerate(prompt_lengths):
            labels[index, :prompt_len] = -100

        outputs = self.model(
            input_ids=batch_input,
            attention_mask=batch_attention,
            labels=labels,
        )
        logits = outputs.logits[:, :-1, :]
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_targets = labels[:, 1:].reshape(-1)
        token_nll = self._functional.cross_entropy(
            flat_logits,
            flat_targets,
            reduction="none",
            ignore_index=-100,
        ).reshape(labels.shape[0], -1)
        token_mask = (labels[:, 1:] != -100).to(self._torch.float32)
        action_nll = (token_nll * token_mask).sum(dim=1)
        action_token_count = token_mask.sum(dim=1).clamp(min=1.0)
        action_nll = action_nll / action_token_count

        grouped = self._group_episodes(episodes, prompt_key)
        advantages = self._compute_advantages(
            episodes=episodes,
            grouped=grouped,
            algorithm=algorithm,
        )
        if algorithm == LearningAlgorithm.GSPO:
            sequence_probabilities = self._sequence_probability(action_nll)
            for index, probability in enumerate(sequence_probabilities):
                adjusted = advantages[index] - self._kl_proxy(probability)
                advantages[index] = max(-0.5, min(0.5, adjusted))

        advantage_tensor = self._torch.tensor(
            advantages,
            device=self._device,
            dtype=self._torch.float32,
        )
        loss = (action_nll * advantage_tensor).mean()
        self._optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self._torch.nn.utils.clip_grad_norm_(
            [
                parameter
                for parameter in self.model.parameters()
                if parameter.requires_grad
            ],
            self.grad_clip,
        )
        self._optimizer.step()

        mean_reward = sum(episode.reward for episode in episodes) / len(episodes)
        return {
            "mean_reward": mean_reward,
            "loss": float(loss.detach().item()),
            "sample_count": len(episodes),
        }

    def serialize_state(
        self,
        *,
        checkpoint_root: Path | None = None,
    ) -> dict[str, Any]:
        metadata = {
            "format": "huggingface_lora_v1",
            "checkpoint_files": {
                "adapter": "adapter.bin",
                "optimizer": "optimizer.pt",
                "serving_adapter_dir": "adapter_peft",
            },
            "state_meta": {
                "model_id": self.model_id,
                "lora_rank": self.lora_rank,
                "lora_alpha": self.lora_alpha,
                "lora_dropout": self.lora_dropout,
                "lora_target_modules": list(self.lora_target_modules),
                "max_sequence_length": self.max_sequence_length,
                "generation_max_new_tokens": self.generation_max_new_tokens,
                "generation_temperature": self.generation_temperature,
                "generation_top_p": self.generation_top_p,
                "random_seed": self.random_seed,
                "learning_rate": self.learning_rate,
            },
        }

        if checkpoint_root is None:
            return metadata

        checkpoint_root.mkdir(parents=True, exist_ok=True)
        serving_adapter_dir = checkpoint_root / metadata["checkpoint_files"][
            "serving_adapter_dir"
        ]
        self.model.save_pretrained(serving_adapter_dir)
        self._torch.save(
            self._extract_lora_state(),
            checkpoint_root / metadata["checkpoint_files"]["adapter"],
        )
        self._torch.save(
            self._optimizer.state_dict(),
            checkpoint_root / metadata["checkpoint_files"]["optimizer"],
        )
        return metadata

    def restore_state(
        self,
        state: dict[str, Any],
        *,
        checkpoint_root: Path | None = None,
    ) -> None:
        if state.get("format") != "huggingface_lora_v1":
            raise ValueError("Unsupported learner state format")
        if checkpoint_root is None:
            raise ValueError("checkpoint_root is required for external adapter restore")

        files = state.get("checkpoint_files", {})
        adapter_file = files.get("adapter")
        if not isinstance(adapter_file, str):
            adapter_file = "adapter.bin"
        adapter_path = checkpoint_root / adapter_file
        if not adapter_path.exists():
            legacy_path = checkpoint_root / "adapter.safetensors"
            if legacy_path.exists():
                adapter_path = legacy_path
            else:
                raise ValueError("Adapter checkpoint file is missing.")
        if adapter_path.name == "adapter.safetensors":
            with adapter_path.open("rb") as adapter_file_handle:
                if adapter_file_handle.read(1) == b"{":
                    raise ValueError(
                        "adapter.safetensors appears to contain JSON metadata, "
                        "not a tensor payload."
                    )

        adapter_payload = self._torch.load(
            adapter_path,
            map_location=self._device,
            weights_only=False,
        )
        if isinstance(adapter_payload, dict) and "lora_state" in adapter_payload:
            adapter_state = adapter_payload["lora_state"]
        else:
            adapter_state = adapter_payload
        self._load_lora_state(adapter_state)

        optimizer_file = files.get("optimizer")
        if isinstance(optimizer_file, str):
            optimizer_path = checkpoint_root / optimizer_file
            if optimizer_path.exists():
                optimizer_state = self._torch.load(
                    optimizer_path,
                    map_location=self._device,
                    weights_only=False,
                )
                self._optimizer.load_state_dict(optimizer_state)

        if "state_meta" in state and isinstance(state["state_meta"], dict):
            meta = state["state_meta"]
            if "random_seed" in meta:
                self.set_seed(int(meta["random_seed"]))
            if "learning_rate" in meta:
                self.set_learning_rate(float(meta["learning_rate"]))

    def generate(
        self,
        prompts: list[str],
        adapter_version: str,
        iteration: int,
    ) -> list[RolloutChoice]:
        """Generate one response per prompt from the current adapter."""
        if not prompts:
            return []

        batched_input = self.tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_sequence_length,
            padding=True,
        )
        model_inputs = self._to_device(batched_input)

        with self._torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=model_inputs["input_ids"],
                attention_mask=model_inputs["attention_mask"],
                max_new_tokens=self.generation_max_new_tokens,
                do_sample=True,
                top_p=self.generation_top_p,
                temperature=self.generation_temperature,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        prompt_length = model_inputs["attention_mask"].sum(dim=1).tolist()
        choices: list[RolloutChoice] = []
        for prompt, full_ids, prompt_len in zip(prompts, generated_ids, prompt_length):
            decoded = self.tokenizer.decode(
                full_ids[int(prompt_len) :],
                skip_special_tokens=True,
            ).strip()
            probabilities = {"text": 1.0}
            choices.append(
                RolloutChoice(
                    prompt=prompt,
                    action=decoded,
                    action_index=0,
                    probabilities=probabilities,
                    adapter_version=adapter_version,
                    iteration=iteration,
                )
            )
        return choices

    def _build_input_tensors(self, prompt: str, action: str) -> dict[str, Any]:
        completion_text = f"{prompt}{self.action_separation}{action}"
        tokenized_prompt = self._tokenize_text(prompt)
        tokenized_full = self._tokenize_text(completion_text)

        input_ids = tokenized_full["input_ids"]
        attention_mask = tokenized_full["attention_mask"]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "prompt_len": min(len(tokenized_prompt["input_ids"]), len(input_ids)),
        }

    def _tokenize_text(self, text: str) -> dict[str, list[int]]:
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_sequence_length,
            return_tensors=None,
        )
        return {
            "input_ids": list(encoded["input_ids"]),
            "attention_mask": list(encoded["attention_mask"]),
        }

    def _pad(self, sequences: list[list[int]], fill_value: int = 0):
        max_len = max((len(sequence) for sequence in sequences), default=1)
        return self._torch.stack(
            [
                self._torch.tensor(
                    sequence + [fill_value] * (max_len - len(sequence)),
                    dtype=self._torch.long,
                )
                for sequence in sequences
            ],
            dim=0,
        )

    def _to_device(self, tensors: dict[str, Any]) -> dict[str, Any]:
        return {
            name: tensor.to(self._device) if hasattr(tensor, "to") else tensor
            for name, tensor in tensors.items()
        }

    @staticmethod
    def _group_episodes(
        episodes: list[RolloutEpisode],
        prompt_key: str,
    ) -> dict[str, list[tuple[int, RolloutEpisode]]]:
        grouped: dict[str, list[tuple[int, RolloutEpisode]]] = defaultdict(list)
        for index, episode in enumerate(episodes):
            group_id = episode.group_id if prompt_key == "group_id" else episode.prompt
            if group_id is None:
                group_id = ""
            grouped[group_id].append((index, episode))
        return grouped

    def _compute_advantages(
        self,
        episodes: list[RolloutEpisode],
        grouped: dict[str, list[tuple[int, RolloutEpisode]]],
        algorithm: LearningAlgorithm,
    ) -> list[float]:
        if algorithm == LearningAlgorithm.BASIC:
            advantages: list[float] = []
            for episode in episodes:
                advantages.append(episode.reward - self._running_baseline)
            reward_values = [episode.reward for episode in episodes]
            self._running_baseline = (
                0.95 * self._running_baseline
                + 0.05 * mean(reward_values)
            )
            return advantages

        raw_advantages: dict[int, float] = {}
        for _, group_episodes in grouped.items():
            rewards = [episode.reward for _, episode in group_episodes]
            group_mean = mean(rewards)
            variance = (
                sum((reward - group_mean) ** 2 for reward in rewards)
                / len(rewards)
            )
            group_std = variance ** 0.5
            for index, episode in group_episodes:
                if group_std < 1e-8:
                    raw_advantages[index] = episode.reward - group_mean
                else:
                    raw_advantages[index] = (episode.reward - group_mean) / group_std
        return [raw_advantages[index] for index in range(len(episodes))]

    def _sequence_probability(self, sequence_nll: Any) -> list[float]:
        probabilities = self._torch.exp(-sequence_nll).tolist()
        return [float(value) for value in probabilities]

    def _extract_lora_state(self) -> dict[str, Any]:
        get_state = getattr(self.model, "get_peft_model_state_dict", None)
        if callable(get_state):
            return get_state()
        return {
            name: parameter.detach().cpu()
            for name, parameter in self.model.state_dict().items()
            if "lora" in name.lower()
        }

    def _load_lora_state(self, adapter_state: dict[str, Any]) -> None:
        self.model.load_state_dict(adapter_state, strict=False)

    def _set_trainable_only_lora(self) -> None:
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        for name, parameter in self.model.named_parameters():
            if "lora" in name.lower():
                parameter.requires_grad = True

    @staticmethod
    def _kl_proxy(probability: float) -> float:
        return 0.2 * abs(probability - 0.5)

    def _resolve_device(self, requested: str):
        if requested == "auto":
            return self._torch.device(
                "cuda" if self._torch.cuda.is_available() else "cpu"
            )
        return self._torch.device(requested)

    def _seed_everything(self, seed: int) -> None:
        import random

        random.seed(seed)
        self._torch.manual_seed(seed)
        if self._torch.cuda.is_available():
            self._torch.cuda.manual_seed_all(seed)

    def _ensure_tokenizer_tokens(self) -> None:
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.tokenizer.eos_token is None:
            fallback_eos = self.tokenizer.bos_token
            if fallback_eos is None:
                fallback_eos = self.tokenizer.eos_token
            if fallback_eos is not None:
                self.tokenizer.eos_token = fallback_eos
