import os

import pytest

from cusorl.learning import HuggingFacePolicyLearner
from cusorl.learning.trajectory import RolloutEpisode
from cusorl.monarch.models import LearningAlgorithm

RUN_HF_ITESTS = os.environ.get("CUSORL_HF_ITESTS", "0") == "1"

pytestmark = pytest.mark.skipif(
    not RUN_HF_ITESTS,
    reason="Set CUSORL_HF_ITESTS=1 to run optional HF learner tests.",
)


def _mini_episodes() -> list[RolloutEpisode]:
    return [
        RolloutEpisode(
            prompt="Return only 'yes':",
            action="yes",
            action_index=0,
            probabilities={},
            reward=1.0,
            adapter_version="seed",
            iteration=1,
        ),
        RolloutEpisode(
            prompt="Return only 'no':",
            action="no",
            action_index=0,
            probabilities={},
            reward=-1.0,
            adapter_version="seed",
            iteration=1,
        ),
    ]


def test_huggingface_roundtrip_and_resume(tmp_path):
    model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    learner = HuggingFacePolicyLearner(
        model_id=model_id,
        device="cpu",
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0.05,
        max_sequence_length=64,
        generation_max_new_tokens=8,
    )
    metrics = learner.train_step(_mini_episodes(), algorithm=LearningAlgorithm.GRPO)
    assert metrics["sample_count"] == 2

    state = learner.serialize_state(checkpoint_root=tmp_path)
    assert state["format"] == "huggingface_lora_v1"
    assert (tmp_path / "adapter.bin").exists()
    assert (tmp_path / "optimizer.pt").exists()
    assert (tmp_path / "adapter_peft").is_dir()

    restored = HuggingFacePolicyLearner(
        model_id=model_id,
        device="cpu",
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0.05,
        max_sequence_length=64,
        generation_max_new_tokens=8,
    )
    restored.restore_state(state, checkpoint_root=tmp_path)

    generations = restored.generate(
        ["Return only 'yes':"],
        adapter_version="seed",
        iteration=2,
    )
    assert len(generations) == 1
