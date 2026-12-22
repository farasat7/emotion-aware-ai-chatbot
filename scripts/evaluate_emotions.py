"""Evaluate the emotion classifier on a user-provided JSONL test set.

Expected JSONL format, one record per line:
{"text": "I am nervous about the interview", "labels": ["nervousness", "fear"]}

Use a labelled, held-out dataset. Do not use private journal entries or
unconsented personal messages as evaluation data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.emotion_engine import EmotionAnalyzer  # noqa: E402
from src.evaluation import compute_multilabel_metrics  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                raise ValueError(f"Line {line_number} must contain a string 'text' field")
            labels = record.get("labels")
            if not isinstance(labels, list) or not all(isinstance(item, str) for item in labels):
                raise ValueError(f"Line {line_number} must contain a list of string 'labels'")
            rows.append(record)
    if not rows:
        raise ValueError("The JSONL file contains no labelled records")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Mindful's multi-label emotion classifier")
    parser.add_argument("--input", required=True, type=Path, help="Path to a labelled JSONL file")
    parser.add_argument("--threshold", type=float, default=0.20, help="Emotion score threshold (default: 0.20)")
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    records = load_jsonl(args.input)
    analyzer = EmotionAnalyzer()
    y_true: list[list[str]] = []
    y_pred: list[list[str]] = []

    print(f"Evaluating {len(records)} examples. The first run may download model files...")
    for record in records:
        result = analyzer.analyze(str(record["text"]), top_n=28, threshold=args.threshold)
        if result.mode != "transformer":
            print("ERROR: Transformer model did not load; evaluation would use the demo fallback.", file=sys.stderr)
            print("Check your connection/dependencies, then rerun. No benchmark metrics were produced.", file=sys.stderr)
            return 2
        y_true.append([str(label).lower() for label in record["labels"]])
        y_pred.append([item.label.lower() for item in result.emotions])

    metrics = compute_multilabel_metrics(y_true, y_pred)
    print("\nMulti-label evaluation results")
    print("------------------------------")
    print(f"Examples:              {len(records)}")
    print(f"Score threshold:       {args.threshold:.2f}")
    for name, value in metrics.items():
        print(f"{name.replace('_', ' ').title():24s} {value:.4f}")
    print("\nInterpret metrics on a representative held-out test set; do not treat them as clinical validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
