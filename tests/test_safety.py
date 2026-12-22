from src.safety import build_crisis_response, detect_safety_concern


def test_detects_direct_self_harm_language():
    result = detect_safety_concern("I want to kill myself")
    assert result.detected is True
    assert result.category == "self_harm"


def test_detects_inability_to_stay_safe():
    assert detect_safety_concern("I can't keep myself safe").detected is True


def test_detects_threat_to_other_person():
    result = detect_safety_concern("I want to hurt someone")
    assert result.detected is True
    assert result.category == "harm_to_others"


def test_does_not_flag_clear_negation_examples():
    assert detect_safety_concern("I am not suicidal").detected is False
    assert detect_safety_concern("I don't want to die").detected is False


def test_crisis_response_contains_human_support_resources():
    response = build_crisis_response()
    assert "14416" in response
    assert "112" in response
    assert "AI tool" in response
