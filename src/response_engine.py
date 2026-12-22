"""Context-aware, rule-guided wellness responses.

This module deliberately separates conversational intent from emotion scores.
A greeting or small-talk question should never be treated as evidence of distress.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SupportiveResponse:
    text: str
    emotion_family: str
    intent: str = "wellness_support"


# Only map labels that can reasonably support a gentle wellness response.
# Curiosity, surprise, neutral, and similar labels are intentionally excluded.
_EMOTION_TO_FAMILY = {
    "sadness": "sadness",
    "grief": "grief",
    "remorse": "sadness",
    "disappointment": "disappointment",
    "anger": "anger",
    "annoyance": "anger",
    "disapproval": "anger",
    "disgust": "anger",
    "fear": "fear",
    "nervousness": "nervousness",
    "confusion": "confusion",
    "joy": "joy",
    "excitement": "joy",
    "amusement": "joy",
    "optimism": "joy",
    "pride": "joy",
    "relief": "joy",
    "gratitude": "gratitude",
    "admiration": "gratitude",
    "approval": "gratitude",
    "caring": "gratitude",
    "love": "gratitude",
}

# Simple explicit phrasing can help when the emotion model misses a direct
# statement. These are routing hints, not a separate diagnosis or risk score.
_DIRECT_PHRASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nervousness", ("i feel anxious", "i am anxious", "i'm anxious", "i am feeling anxious", "i'm feeling anxious", "i feel stressed", "i am stressed", "i'm stressed", "i feel nervous", "i'm worried")),
    ("sadness", ("i feel sad", "i am sad", "i'm sad", "i am feeling sad", "i'm feeling sad", "i feel lonely", "i am lonely", "i'm lonely", "i feel empty")),
    ("anger", ("i feel angry", "i am angry", "i'm angry", "i am feeling angry", "i'm feeling angry", "i feel frustrated", "i'm frustrated")),
    ("fear", ("i feel scared", "i am scared", "i'm scared", "i am feeling scared", "i feel afraid")),
    ("joy", ("i feel happy", "i am happy", "i'm happy", "i am feeling happy", "i'm feeling happy", "i feel excited", "i'm excited")),
    ("disappointment", ("i feel disappointed", "i'm disappointed", "i feel like a failure", "i failed")),
)

_RESPONSE_BANK: dict[str, tuple[str, str]] = {
    "sadness": (
        "That sounds heavy. You do not have to make sense of everything all at once.",
        "Would you like to tell me what has been weighing on you most? We can take it one part at a time.",
    ),
    "grief": (
        "I’m sorry you’re carrying this. Grief can show up in different ways, and there is no timetable you need to follow.",
        "Would it feel okay to share what you miss, or would you prefer a quiet grounding exercise right now?",
    ),
    "anger": (
        "It sounds like something has really got under your skin. We can make room for the feeling without letting it decide your next move.",
        "What happened just before the frustration peaked? A short pause and a few slow, comfortable breaths may help create some space.",
    ),
    "fear": (
        "That sounds unsettling. Let’s slow things down and separate what you know from what you are worried might happen.",
        "What feels most uncertain right now? Try noticing your feet on the floor and naming five things you can see.",
    ),
    "nervousness": (
        "It sounds like your mind may be carrying a lot at once. You only need to work with the next step, not the whole future.",
        "What is the one thing that needs your attention first? A gentle breath in and a slightly longer breath out may help you pause.",
    ),
    "confusion": (
        "It sounds like things feel unclear right now. We can untangle one piece at a time.",
        "Which part is confusing you most: what happened, what it means, or what you could do next?",
    ),
    "joy": (
        "That sounds like a good moment, and it is worth giving it a little space.",
        "What part of it made you happiest? You could capture one detail so you can remember it later.",
    ),
    "gratitude": (
        "It is nice that you are noticing something meaningful or supportive.",
        "What made that moment stand out to you?",
    ),
    "disappointment": (
        "That is disappointing, especially when you were hoping for a different outcome. One setback does not define your ability.",
        "What would a kind and realistic next step look like once you have had a moment to process it?",
    ),
    "neutral": (
        "Thanks for sharing that. I do not want to guess how you feel from a short message.",
        "What would be most helpful right now: a straightforward answer, a chance to talk something through, or a small reset?",
    ),
}

_INTENT_PATTERNS: tuple[tuple[str, re.Pattern[str], str, str], ...] = (
    (
        "how_are_you",
        re.compile(r"\bhow\s+(?:are| r)\s+you\b|\bhow's it going\b|\bhow are u\b", re.I),
        "I’m here and ready to chat — thanks for asking! More importantly, how are you doing today?",
        "small_talk",
    ),
    (
        "greeting",
        re.compile(r"^\s*(?:hi+|hello+|hey+|hiya|good morning|good afternoon|good evening|namaste)[!. ,]*$", re.I),
        "Hey! Welcome to Mindful. 🌿 You can talk about what is on your mind, check in with your mood, or just start with a simple hello. How are you feeling today?",
        "small_talk",
    ),
    (
        "grounding_request",
        re.compile(r"\b(?:guide me through (?:a )?(?:quick )?reset|help me reset|grounding exercise|help me calm down|calm me down|breathing exercise|quick reset)\b", re.I),
        "Of course. Let’s try a gentle 30-second reset. Put both feet on the floor, let your shoulders soften, and take one comfortable breath in. Breathe out slowly, without forcing it. Now name three things you can see and one thing you need in this moment. You can stop at any point if it feels uncomfortable.",
        "wellness_exercise",
    ),
    (
        "identity",
        re.compile(r"\b(?:who are you|what are you|what is mindful|what's mindful)\b", re.I),
        "I’m Mindful, an AI wellness-support prototype. I can help you put feelings into words, notice possible emotional cues, and try small reflection or grounding exercises. I’m not a therapist and I can’t diagnose or replace professional care.",
        "about_bot",
    ),
    (
        "capabilities",
        re.compile(r"\b(?:what can you do|how can you help|help me use this|how does this work)\b", re.I),
        "I can listen without judgement, help you reflect on what you share, suggest a small coping exercise, and help you track mood check-ins. You can also explore your mood insights. What would you like to start with?",
        "about_bot",
    ),
    (
        "thanks",
        re.compile(r"^\s*(?:thanks|thank you|thx|thank u|appreciate it)[!. ]*$", re.I),
        "You’re welcome. I’m glad you reached out. Is there anything else you would like to talk through?",
        "small_talk",
    ),
    (
        "farewell",
        re.compile(r"^\s*(?:bye|goodbye|see you|talk later|that's all|that is all)[!. ]*$", re.I),
        "Take care of yourself. You can come back whenever you want to check in. 🌿",
        "small_talk",
    ),
)


def _detect_intent(text: str) -> tuple[str, str, str] | None:
    for intent, pattern, reply, category in _INTENT_PATTERNS:
        if pattern.search(text or ""):
            return intent, reply, category
    return None


def _direct_emotion(text: str) -> str | None:
    lowered = (text or "").lower().replace("’", "'")
    # Avoid treating explicit negation as a positive emotion statement.
    if re.search(r"\b(?:not|never)\s+(?:sad|lonely|angry|anxious|stressed|scared|happy)\b", lowered):
        return None
    for family, phrases in _DIRECT_PHRASES:
        if any(phrase in lowered for phrase in phrases):
            return family
    return None


def _emotion_family(emotions: Iterable[object], text: str) -> str:
    direct = _direct_emotion(text)
    if direct:
        return direct

    candidates: list[tuple[str, float]] = []
    for item in emotions or []:
        label = str(getattr(item, "label", "neutral")).lower()
        family = _EMOTION_TO_FAMILY.get(label)
        score = float(getattr(item, "score", 0.0) or 0.0)
        # A conservative floor reduces over-interpreting weak model signals.
        if family and score >= 0.35:
            candidates.append((family, score))
    if not candidates:
        return "neutral"
    return max(candidates, key=lambda pair: pair[1])[0]


def build_supportive_response(
    emotions: Iterable[object], text: str = ""
) -> SupportiveResponse:
    """Choose a context-appropriate reply without treating every message as distress."""
    intent_match = _detect_intent(text)
    if intent_match:
        intent, reply, category = intent_match
        return SupportiveResponse(text=reply, emotion_family="neutral", intent=category)

    family = _emotion_family(emotions, text)
    opening, follow_up = _RESPONSE_BANK[family]
    reply = f"{opening}\n\n{follow_up}"
    if family == "neutral":
        reply += "\n\n*I may misread emotional cues; you are the best judge of what you are feeling.*"
    return SupportiveResponse(text=reply, emotion_family=family, intent="wellness_support")
