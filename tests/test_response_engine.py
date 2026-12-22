from dataclasses import dataclass

from src.response_engine import build_supportive_response


@dataclass
class FakeEmotion:
    label: str
    score: float = 0.82


def test_how_are_you_is_treated_as_small_talk_not_confusion():
    result = build_supportive_response([FakeEmotion("curiosity", 0.56)], text="how are you")
    assert result.intent == "small_talk"
    assert "thanks for asking" in result.text.lower()
    assert "everything figured out" not in result.text.lower()


def test_greeting_gets_a_greeting_response():
    result = build_supportive_response([FakeEmotion("neutral", 0.97)], text="hello")
    assert result.intent == "small_talk"
    assert "welcome to mindful" in result.text.lower()


def test_capabilities_question_is_answered_directly():
    result = build_supportive_response([], text="what can you do?")
    assert result.intent == "about_bot"
    assert "mood" in result.text.lower()


def test_nervousness_response_contains_contextual_support():
    result = build_supportive_response([FakeEmotion("nervousness")], text="I have an exam tomorrow")
    assert result.emotion_family == "nervousness"
    assert "next step" in result.text.lower()


def test_direct_emotion_phrase_can_help_when_model_misses_it():
    result = build_supportive_response([FakeEmotion("neutral", 0.97)], text="I am feeling sad")
    assert result.emotion_family == "sadness"
    assert "weighing on you" in result.text.lower()


def test_curiosity_is_not_automatically_mapped_to_confusion():
    result = build_supportive_response([FakeEmotion("curiosity", 0.8)], text="Can you explain this?")
    assert result.emotion_family == "neutral"
    assert "i do not want to guess" in result.text.lower()


def test_unknown_emotion_uses_safe_neutral_response():
    result = build_supportive_response([FakeEmotion("unknown-label")])
    assert result.emotion_family == "neutral"
    assert "may misread emotional cues" in result.text.lower()


def test_quick_reset_request_gets_a_grounding_exercise():
    result = build_supportive_response([], text="Can you guide me through a quick reset?")
    assert result.intent == "wellness_exercise"
    assert "three things you can see" in result.text.lower()
