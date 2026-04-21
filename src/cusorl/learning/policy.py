"""Small, deterministic policy learner used as a local RL training primitive."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cusorl.learning.trajectory import RolloutChoice, RolloutEpisode
from cusorl.monarch.models import LearningAlgorithm


@dataclass
class SimplePolicyLearner:
    """A compact policy model.

    The learner uses a bucketed-lookup table with softmax action scores.
    It is intentionally minimal but fully deterministic and testable.
    """

    action_space: tuple[str, ...]
    feature_buckets: int = 16
    learning_rate: float = 0.15
    random_seed: int = 7
    STATE_FORMAT = "simple_policy_v1"

    def __post_init__(self) -> None:
        if not self.action_space:
            raise ValueError("Action space cannot be empty")
        if self.feature_buckets <= 0:
            raise ValueError("feature_buckets must be positive")

        self._rng = random.Random(self.random_seed)
        self._weights = [
            [0.0 for _ in self.action_space]
            for _ in range(self.feature_buckets)
        ]
        self._baseline = [0.0 for _ in range(self.feature_buckets)]

    def set_learning_rate(self, learning_rate: float) -> None:
        self.learning_rate = float(learning_rate)

    def set_seed(self, seed: int) -> None:
        self.random_seed = int(seed)
        self._rng = random.Random(self.random_seed)

    def _bucket(self, prompt: str) -> int:
        bucket_seed = sum(ord(char) for char in prompt)
        return bucket_seed % self.feature_buckets

    def _softmax(self, scores: Iterable[float]) -> tuple[float, ...]:
        scores_list = list(scores)
        max_score = max(scores_list)
        total = 0.0
        exp_scores: list[float] = []
        for score in scores_list:
            value = math.exp(score - max_score)
            exp_scores.append(value)
            total += value

        return tuple(value / total for value in exp_scores)

    def action_probs(self, prompt: str) -> dict[str, float]:
        bucket = self._bucket(prompt)
        probabilities = self._softmax(self._weights[bucket])
        return {
            action: probabilities[index]
            for index, action in enumerate(self.action_space)
        }

    def select_action(
        self,
        prompt: str,
        adapter_version: str,
        iteration: int,
    ) -> RolloutChoice:
        bucket = self._bucket(prompt)
        probabilities = self._softmax(self._weights[bucket])
        sample = self._rng.random()
        cumulative = 0.0
        action_index = 0

        for index, probability in enumerate(probabilities):
            cumulative += probability
            if sample <= cumulative:
                action_index = index
                break

        action = self.action_space[action_index]
        return RolloutChoice(
            prompt=prompt,
            action=action,
            action_index=action_index,
            probabilities={
                action_name: probability
                for action_name, probability in zip(self.action_space, probabilities)
            },
            adapter_version=adapter_version,
            iteration=iteration,
        )

    def train_step(
        self,
        episodes: list[RolloutEpisode],
        algorithm: LearningAlgorithm = LearningAlgorithm.BASIC,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, float]:
        metadata = metadata or {}
        if not episodes:
            return {"mean_reward": 0.0, "loss": 0.0, "sample_count": 0}

        if algorithm in {LearningAlgorithm.GRPO, LearningAlgorithm.GSPO}:
            return self._train_grouped(episodes, algorithm, metadata)

        return self._train_basic(episodes)

    def _train_basic(self, episodes: list[RolloutEpisode]) -> dict[str, float]:
        if not episodes:
            return {"mean_reward": 0.0, "loss": 0.0, "sample_count": 0}

        action_count = len(self.action_space)
        if action_count != len(next(iter(episodes)).probabilities):
            raise ValueError("Episode action count does not match learner action space")

        total_reward = 0.0
        loss = 0.0
        sample_count = 0

        for episode in episodes:
            bucket = self._bucket(episode.prompt)
            probs = self._softmax(self._weights[bucket])
            reward = episode.reward
            total_reward += reward
            sample_count += 1

            advantage = reward - self._baseline[bucket]
            self._baseline[bucket] = 0.9 * self._baseline[bucket] + 0.1 * reward

            for action_index, probability in enumerate(probs):
                target = 1.0 if action_index == episode.action_index else 0.0
                delta = self.learning_rate * (target - probability) * advantage
                self._weights[bucket][action_index] += delta

            loss -= math.log(max(probs[episode.action_index], 1e-12)) * reward

        mean_reward = total_reward / sample_count
        return {
            "mean_reward": mean_reward,
            "loss": loss,
            "sample_count": sample_count,
        }

    def _train_grouped(
        self,
        episodes: list[RolloutEpisode],
        algorithm: LearningAlgorithm,
        metadata: Mapping[str, Any],
    ) -> dict[str, float]:
        group_key = metadata.get("group_key", "prompt")
        grouped: dict[str, list[RolloutEpisode]] = {}
        ungrouped_reward_total = 0.0
        total_episodes = 0

        for episode in episodes:
            key = episode.group_id if group_key == "group_id" else episode.prompt
            if key is None:
                key = ""
            grouped.setdefault(key, []).append(episode)
            ungrouped_reward_total += episode.reward
            total_episodes += 1

        loss = 0.0
        for group_episodes in grouped.values():
            group_rewards = [episode.reward for episode in group_episodes]
            group_mean = sum(group_rewards) / len(group_rewards)
            group_variance = (
                sum((reward - group_mean) ** 2 for reward in group_rewards)
                / len(group_rewards)
            )
            group_std = math.sqrt(group_variance)
            denom = max(group_std, 1e-6)

            for episode in group_episodes:
                bucket = self._bucket(episode.prompt)
                probs = self._softmax(self._weights[bucket])

                if algorithm == LearningAlgorithm.GSPO:
                    advantage = self._squeeze_group_advantage(
                        episode.reward,
                        group_mean,
                        denom,
                        clip=0.5,
                    )
                    for action_index, probability in enumerate(probs):
                        target = 1.0 if action_index == episode.action_index else 0.0
                        penalty = self._kl_proxy(probability)
                        delta = self.learning_rate * (
                            target - probability
                        ) * (advantage - penalty)
                        self._weights[bucket][action_index] += delta
                else:
                    advantage = self._normalize_reward(
                        episode.reward,
                        group_mean,
                        denom,
                    )
                    for action_index, probability in enumerate(probs):
                        target = 1.0 if action_index == episode.action_index else 0.0
                        delta = (
                            self.learning_rate
                            * (target - probability)
                            * advantage
                        )
                        self._weights[bucket][action_index] += delta

                # keep the loss scalar consistent with basic path
                loss -= (
                    math.log(max(probs[episode.action_index], 1e-12))
                    * episode.reward
                )
                self._baseline[bucket] = (
                    0.9 * self._baseline[bucket] + 0.1 * episode.reward
                )

        mean_reward = ungrouped_reward_total / total_episodes
        return {
            "mean_reward": mean_reward,
            "loss": loss,
            "sample_count": total_episodes,
        }

    @staticmethod
    def _normalize_reward(
        reward: float,
        group_mean: float,
        group_std: float,
    ) -> float:
        if group_std <= 1e-12:
            return reward - group_mean
        return (reward - group_mean) / group_std

    @staticmethod
    def _squeeze_group_advantage(
        reward: float,
        group_mean: float,
        group_std: float,
        clip: float,
    ) -> float:
        if group_std <= 1e-12:
            raw = reward - group_mean
        else:
            raw = (reward - group_mean) / group_std
        return float(max(-clip, min(clip, raw)))

    @staticmethod
    def _kl_proxy(probability: float) -> float:
        return math.log1p(1e-12 + (1.0 - probability))

    def serialize_state(
        self,
        *,
        checkpoint_root: Path | None = None,
    ) -> dict[str, object]:
        del checkpoint_root
        return {
            "format": "simple_policy_v1",
            "weights": self._weights,
            "baseline": self._baseline,
            "feature_buckets": self.feature_buckets,
            "action_space": list(self.action_space),
            "learning_rate": self.learning_rate,
            "random_seed": self.random_seed,
        }

    def restore_state(
        self,
        state: dict[str, object],
        *,
        checkpoint_root: Path | None = None,
    ) -> None:
        del checkpoint_root
        weights = state.get("weights")
        baseline = state.get("baseline")
        if (
            not isinstance(weights, list)
            or not isinstance(baseline, list)
        ):
            raise ValueError("Invalid adapter state payload")

        if len(weights) != self.feature_buckets:
            raise ValueError("Adapter state bucket count does not match learner")
        if len(baseline) != self.feature_buckets:
            raise ValueError("Adapter baseline length does not match feature buckets")

        action_space = state.get("action_space")
        if action_space != list(self.action_space):
            raise ValueError("Adapter action space does not match learner")

        self._weights = [list(row) for row in weights]
        self._baseline = [float(value) for value in baseline]
