from dataclasses import dataclass

from cusorl.learning.trajectory import RolloutChoice
from cusorl.serving.rollout import LocalPolicyRolloutBackend, SglangRolloutBackend


@dataclass
class FakeLearner:
    calls: int = 0

    def generate(
        self,
        prompts,
        adapter_version: str,
        iteration: int,
    ) -> list[RolloutChoice]:
        del adapter_version, iteration
        self.calls += 1
        return [
            RolloutChoice(
                prompt=prompt,
                action="ok",
                action_index=0,
                probabilities={"ok": 1.0},
                adapter_version="test",
                iteration=0,
            )
            for prompt in prompts
        ]


def test_local_policy_rollout_backend_calls_learner() -> None:
    learner = FakeLearner()
    backend = LocalPolicyRolloutBackend(learner=learner)
    choices = backend.generate(["a", "b"], "v1", 1)
    assert len(choices) == 2
    assert all(choice.action == "ok" for choice in choices)


def test_sglang_rollout_backend_parses_simple_payload(monkeypatch) -> None:
    responses = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def read(self):
            return "{\"text\": \"done\"}"

    def fake_urlopen(*args, **kwargs):
        del args, kwargs
        responses.append("called")
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    backend = SglangRolloutBackend("https://example.test")
    choices = backend.generate(["prompt"], "v1", 1)
    assert len(choices) == 1
    assert responses
    assert choices[0].action == "done"


def test_sglang_rollout_backend_parses_native_generate_payload(monkeypatch) -> None:
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def read(self):
            return '[{"text": "native-done"}]'

    def fake_urlopen(*args, **kwargs):
        del args, kwargs
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    backend = SglangRolloutBackend("https://example.test")
    choices = backend.generate(["prompt"], "adapter-a", 2)
    assert len(choices) == 1
    assert choices[0].action == "native-done"


def test_sglang_rollout_backend_normalizes_max_tokens_for_generate(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def read(self):
            return '{"text": "done"}'

    def fake_urlopen(request, *args, **kwargs):
        del args, kwargs
        captured["payload"] = request.data.decode("utf-8")
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    backend = SglangRolloutBackend(
        "https://example.test",
        generation_config={"max_tokens": 13},
    )
    backend.generate(["prompt"], "adapter-a", 2)

    assert '"max_new_tokens": 13' in str(captured["payload"])
    assert '"max_tokens"' not in str(captured["payload"])
