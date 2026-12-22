import pytest

from src.llm_engine import LLMConfig, generate_reply


def test_llm_config_requires_all_three_values():
    assert not LLMConfig(api_key="", base_url="https://example.com/v1", model="demo").is_ready
    assert LLMConfig(api_key="secret", base_url="https://example.com/v1", model="demo").is_ready


def test_generate_reply_rejects_unconfigured_provider():
    with pytest.raises(ValueError):
        generate_reply([{"role": "user", "content": "hello"}], LLMConfig("", "", ""))


def test_generate_reply_requires_latest_message_to_be_user():
    config = LLMConfig("secret", "https://example.com/v1", "demo")
    with pytest.raises(ValueError):
        generate_reply([{"role": "assistant", "content": "hello"}], config)


def test_generate_reply_calls_compatible_endpoint(monkeypatch):
    from src import llm_engine

    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "I am here to help."}}]}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse()

    monkeypatch.setattr(llm_engine.requests, "post", fake_post)
    config = LLMConfig("test-key", "https://api.example/v1/", "test-model")
    result = generate_reply(
        [{"role": "user", "content": "How are you?"}],
        config,
    )

    assert result == "I am here to help."
    assert captured["url"] == "https://api.example/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["json"]["model"] == "test-model"


def test_safety_related_turns_are_not_sent_to_hosted_provider(monkeypatch):
    from src import llm_engine

    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "I hear you."}}]}

    def fake_post(url, **kwargs):
        captured.update(kwargs)
        return FakeResponse()

    monkeypatch.setattr(llm_engine.requests, "post", fake_post)
    config = LLMConfig("test-key", "https://api.example/v1", "test-model")
    generate_reply(
        [
            {"role": "user", "content": "I need help", "safety_related": True},
            {"role": "assistant", "content": "Please contact a trusted person.", "safety": True},
            {"role": "user", "content": "Can we talk about tomorrow?"},
        ],
        config,
    )
    sent_messages = captured["json"]["messages"]
    assert all("Please contact a trusted person" not in item["content"] for item in sent_messages)
    assert all("I need help" not in item["content"] for item in sent_messages)
