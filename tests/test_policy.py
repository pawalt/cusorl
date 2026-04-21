from cusorl.learning import SimplePolicyLearner
from cusorl.learning.trajectory import RolloutEpisode
from cusorl.monarch.models import LearningAlgorithm


def test_simple_policy_updates_weights_for_positive_reward() -> None:
    learner = SimplePolicyLearner(
        action_space=("A", "B"),
        feature_buckets=4,
        learning_rate=0.3,
    )

    choice = learner.select_action("sample prompt", "v1", 1)
    episode = RolloutEpisode(
        prompt="sample prompt",
        action=choice.action,
        action_index=choice.action_index,
        probabilities=choice.probabilities,
        reward=1.0,
        adapter_version="v1",
        iteration=1,
    )

    metrics = learner.train_step((episode,))
    assert metrics["sample_count"] == 1
    assert metrics["mean_reward"] == 1.0
    assert metrics["loss"] >= 0.0


def test_simple_policy_sampling_is_deterministic_with_seed() -> None:
    first = SimplePolicyLearner(
        action_space=("left", "right"),
        feature_buckets=8,
        learning_rate=0.1,
        random_seed=13,
    )
    second = SimplePolicyLearner(
        action_space=("left", "right"),
        feature_buckets=8,
        learning_rate=0.1,
        random_seed=13,
    )

    first_sample = first.select_action("same prompt", "seeded", 1)
    second_sample = second.select_action("same prompt", "seeded", 1)

    assert first_sample.action_index == second_sample.action_index
    assert first_sample.action == second_sample.action


def test_simple_policy_supports_grpo_grouped_updates() -> None:
    learner = SimplePolicyLearner(
        action_space=("A", "B"),
        feature_buckets=2,
        learning_rate=0.4,
    )
    choice_one = learner.select_action("prompt", "v1", 1)
    choice_two = learner.select_action("prompt", "v1", 1)

    episodes = (
        RolloutEpisode(
            prompt="prompt",
            action=choice_one.action,
            action_index=choice_one.action_index,
            probabilities=choice_one.probabilities,
            reward=1.0,
            adapter_version="v1",
            iteration=1,
            group_id="prompt",
        ),
        RolloutEpisode(
            prompt="prompt",
            action=choice_two.action,
            action_index=choice_two.action_index,
            probabilities=choice_two.probabilities,
            reward=0.0,
            adapter_version="v1",
            iteration=1,
            group_id="prompt",
        ),
    )
    metrics = learner.train_step(
        list(episodes),
        algorithm=LearningAlgorithm.GRPO,
    )

    assert metrics["sample_count"] == 2
    assert metrics["mean_reward"] == 0.5


def test_simple_policy_supports_gspo_grouped_updates() -> None:
    learner = SimplePolicyLearner(
        action_space=("A", "B"),
        feature_buckets=2,
        learning_rate=0.3,
    )
    choice_one = learner.select_action("prompt", "v1", 1)
    choice_two = learner.select_action("prompt", "v1", 1)

    episodes = (
        RolloutEpisode(
            prompt="prompt",
            action=choice_one.action,
            action_index=choice_one.action_index,
            probabilities=choice_one.probabilities,
            reward=1.0,
            adapter_version="v1",
            iteration=1,
            group_id="prompt",
        ),
        RolloutEpisode(
            prompt="prompt",
            action=choice_two.action,
            action_index=choice_two.action_index,
            probabilities=choice_two.probabilities,
            reward=-1.0,
            adapter_version="v1",
            iteration=1,
            group_id="prompt",
        ),
    )
    metrics = learner.train_step(
        list(episodes),
        algorithm=LearningAlgorithm.GSPO,
    )

    assert metrics["sample_count"] == 2
    assert metrics["mean_reward"] == 0.0
