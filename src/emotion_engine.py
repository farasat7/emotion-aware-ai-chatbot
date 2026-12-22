"""Emotion analysis using a local Hugging Face model with a demo fallback.

The classifier estimates emotion expressed in text. Scores are not clinical
measurements and must not be interpreted as diagnoses or risk probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

MODEL_NAME = "SamLowe/roberta-base-go_emotions"


@dataclass(frozen=True)
class EmotionScore:
    label: str
    score: float


@dataclass(frozen=True)
class EmotionAnalysis:
    emotions: list[EmotionScore]
    mode: str

    @property
    def primary_emotion(self) -> str:
        return self.emotions[0].label if self.emotions else "neutral"


# This deliberately small lexicon only keeps the application usable if the
# transformer cannot be downloaded. It is not a substitute for the AI model.
_FALLBACK_TERMS: dict[str, tuple[str, ...]] = {
    "joy": ("happy", "happier", "joy", "excited", "great", "wonderful", "amazing", "glad"),
    "sadness": ("sad", "down", "empty", "lonely", "unhappy", "heartbroken", "hopeless", "crying"),
    "anger": ("angry", "furious", "annoyed", "frustrated", "irritated", "mad"),
    "fear": ("scared", "afraid", "terrified", "fear", "unsafe"),
    "nervousness": ("anxious", "anxiety", "nervous", "worried", "overwhelmed", "stress", "stressed"),
    "gratitude": ("thankful", "grateful", "appreciate", "thanks"),
    "confusion": ("confused", "uncertain", "don't understand", "do not understand", "lost"),
    "love": ("love", "caring", "adore", "miss them"),
    "disappointment": ("disappointed", "let down", "failed", "failure"),
    "relief": ("relieved", "finally", "a weight off"),
}


class EmotionAnalyzer:
    """Load a multi-label transformer lazily; use a labelled fallback on failure."""

    def __init__(self, model_name: str = MODEL_NAME, prefer_transformer: bool = True) -> None:
        self.model_name = model_name
        self.prefer_transformer = prefer_transformer
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None
        self._load_attempted = False
        self.load_error: str | None = None

    @property
    def mode(self) -> str:
        return "transformer" if self._model is not None else "fallback"

    def _load_model(self) -> bool:
        if self._load_attempted:
            return self._model is not None
        self._load_attempted = True
        if not self.prefer_transformer:
            return False
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.eval()
            self._torch = torch
            return True
        except Exception as exc:  # graceful local fallback for download/runtime issues
            self.load_error = f"{type(exc).__name__}: {exc}"
            self._tokenizer = None
            self._model = None
            self._torch = None
            return False

    def analyze(self, text: str, top_n: int = 3, threshold: float = 0.20) -> EmotionAnalysis:
        cleaned = (text or "").strip()
        if not cleaned:
            return EmotionAnalysis([EmotionScore("neutral", 0.0)], self.mode)

        if self._load_model():
            try:
                assert self._tokenizer is not None and self._model is not None and self._torch is not None
                encoded = self._tokenizer(
                    cleaned,
                    return_tensors="pt",
                    truncation=True,
                    max_length=256,
                )
                with self._torch.no_grad():
                    logits = self._model(**encoded).logits[0]
                    probabilities = self._torch.sigmoid(logits).cpu().tolist()
                id2label = self._model.config.id2label
                scores = [
                    EmotionScore(str(id2label[index]).lower(), float(score))
                    for index, score in enumerate(probabilities)
                ]
                scores.sort(key=lambda item: item.score, reverse=True)
                selected = [item for item in scores if item.score >= threshold][:top_n]
                if not selected and scores:
                    selected = scores[:1]
                return EmotionAnalysis(selected, "transformer")
            except Exception as exc:
                self.load_error = f"Inference error: {type(exc).__name__}: {exc}"
                self._model = None

        return EmotionAnalysis(self._fallback_analyze(cleaned, top_n), "fallback")

    @staticmethod
    def _fallback_analyze(text: str, top_n: int) -> list[EmotionScore]:
        lowered = text.lower()
        found: list[EmotionScore] = []
        for emotion, terms in _FALLBACK_TERMS.items():
            matches = sum(1 for term in terms if term in lowered)
            if matches:
                # Heuristic score for display only. Do not present as calibrated confidence.
                found.append(EmotionScore(emotion, min(0.35 + 0.12 * matches, 0.75)))
        found.sort(key=lambda item: item.score, reverse=True)
        return found[:top_n] if found else [EmotionScore("neutral", 0.30)]


@lru_cache(maxsize=1)
def get_shared_analyzer() -> EmotionAnalyzer:
    """Optional cache for non-Streamlit integrations and scripts."""
    return EmotionAnalyzer()
