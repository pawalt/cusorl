"""Reward helper tests."""

from cusorl.rewards import NumericAnswerReward


def test_numeric_answer_reward_matches_marked_gsm_style_answer() -> None:
    reward = NumericAnswerReward(expectations={"2+2?": "#### 4"})

    assert reward.score("2+2?", "Let's compute: 4", {}) == 0.0
    assert reward.score("2+2?", "The answer is 4. #### 4", {}) == 1.0


def test_numeric_answer_reward_handles_comma_and_float() -> None:
    reward = NumericAnswerReward(expectations={"calc": "The answer is 1,234"})

    assert reward.score("calc", "1,234", {}) == 1.0
    assert reward.score("calc", "1235", {}) == 0.0


def test_numeric_answer_reward_uses_default_when_missing_or_unparseable() -> None:
    reward = NumericAnswerReward(expectations={"known": "5"}, default=-1.0)

    assert reward.score("known", "no number here", {}) == -1.0
    assert reward.score("unknown", "#### 5", {}) == -1.0
