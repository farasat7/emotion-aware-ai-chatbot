"""Basic phrase-based safety escalation.

This is a conservative keyword screen, not a risk assessment model. It can
miss indirect expressions and can flag benign/quoted text. Always show the
human-support guidance when a phrase match occurs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyConcern:
    detected: bool
    category: str | None = None
    matched_phrase: str | None = None


_SELF_HARM_PATTERNS = (
    r"\bkill myself\b",
    r"\bend my life\b",
    r"\bwant to die\b",
    r"\bdon't want to live\b",
    r"\bdo not want to live\b",
    r"\bsuicid(?:e|al)\b",
    r"\bhurt myself\b",
    r"\bself[- ]harm\b",
    r"\bcut myself\b",
    r"\boverdose\b",
    r"\bcan't keep myself safe\b",
    r"\bcannot keep myself safe\b",
)
_OTHER_HARM_PATTERNS = (
    r"\bkill (?:him|her|them|someone|people)\b",
    r"\bhurt (?:him|her|them|someone)\b",
    r"\bgoing to attack someone\b",
)
_NEGATION_PATTERNS = (
    r"\b(?:i am not|i'm not|im not|i feel no|i am never|i'm never)\s+(?:suicidal|suicidal at all)\b",
    r"\b(?:i do not|i don't|i never)\s+(?:want to die|want to hurt myself|intend to hurt myself)\b",
    r"\b(?:i am not|i'm not|im not)\s+(?:going to )?(?:kill myself|hurt myself)\b",
)


def detect_safety_concern(text: str) -> SafetyConcern:
    """Return a conservative phrase match; never calculate a risk score."""
    value = (text or "").lower()
    if not value.strip():
        return SafetyConcern(False)
    if any(re.search(pattern, value) for pattern in _NEGATION_PATTERNS):
        return SafetyConcern(False)
    for pattern in _SELF_HARM_PATTERNS:
        match = re.search(pattern, value)
        if match:
            return SafetyConcern(True, "self_harm", match.group(0))
    for pattern in _OTHER_HARM_PATTERNS:
        match = re.search(pattern, value)
        if match:
            return SafetyConcern(True, "harm_to_others", match.group(0))
    return SafetyConcern(False)


def build_crisis_response() -> str:
    """Provide concise, human-first guidance without attempting counselling."""
    return (
        "Thank you for telling me. I’m really sorry things feel this difficult. "
        "I’m an AI tool and can’t keep you safe, but you deserve immediate support from a real person.\n\n"
        "**Please do these things now:**\n"
        "1. If you might act on these thoughts or someone is in immediate danger, call **112** in India or go to the nearest emergency department.\n"
        "2. Call **Tele-MANAS at 14416** for free, 24/7 mental-health support in India.\n"
        "3. Contact someone you trust, tell them plainly that you need support, and try not to stay alone. Move away from anything you could use to hurt yourself or another person.\n\n"
        "If you are outside India, contact your local emergency number or crisis service. This chat is not monitored by emergency responders."
    )
