"""Optional OpenAI-compatible chat completion client.

Cloud generation is disabled unless the user configures credentials and opts in.
The module intentionally accepts a generic OpenAI-compatible endpoint so the
project is not tied to one vendor or model name.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import requests


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str

    @property
    def is_ready(self) -> bool:
        return bool(self.api_key.strip() and self.base_url.strip() and self.model.strip())


SYSTEM_PROMPT = """You are Mindful, a warm, calm, non-judgmental wellness-support companion.
Your role is limited to supportive conversation, reflection, and low-risk wellbeing
practices. You are not a therapist or clinician. Never diagnose a condition, prescribe
medication, recommend changing medication, or claim certainty about someone's mental
state. Do not present generic platitudes as if they answer the user's actual question.
Answer the user's direct question first when it is ordinary conversation or a factual
question. Be concise, specific to the context, and ask at most one gentle follow-up
question. Do not overinterpret emotion-classifier labels. Do not give emergency or
self-harm counselling instructions beyond encouraging immediate human support and
local emergency services. If the user may be in immediate danger, encourage contacting
local emergency services and a trusted person. Do not pretend that this chat is monitored.
"""


def generate_reply(
    messages: Iterable[dict[str, str]],
    config: LLMConfig,
    timeout_seconds: int = 35,
) -> str:
    """Generate one reply from a configured OpenAI-compatible chat endpoint."""
    if not config.is_ready:
        raise ValueError("The optional AI provider is not fully configured.")

    history = []
    for message in list(messages)[-10:]:
        # Safety-screened turns are deliberately excluded from cloud context.
        if message.get("safety_related") or message.get("safety"):
            continue
        role = message.get("role", "")
        content = str(message.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            history.append({"role": role, "content": content[:4000]})

    if not history or history[-1]["role"] != "user":
        raise ValueError("The latest chat message must be from the user.")

    url = config.base_url.rstrip("/") + "/chat/completions"
    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": config.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *history],
            "temperature": 0.6,
            "max_tokens": 350,
        },
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    payload = response.json()
    content = payload["choices"][0]["message"]["content"]
    if isinstance(content, list):
        # Some compatible endpoints return text as a list of content parts.
        content = "\n".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    reply = str(content).strip()
    if not reply:
        raise ValueError("The AI provider returned an empty response.")
    return reply
