# Evaluation data

The evaluation script expects a user-provided JSONL file with one example per line:

```json
{"text": "I am nervous about the interview", "labels": ["nervousness", "fear"]}
{"text": "I feel grateful for my friends", "labels": ["gratitude", "love"]}
```

These are illustrative schema examples, not a validated benchmark. Build or select a properly licensed, consented, representative held-out dataset before reporting model performance. Do not add private journal entries, identifiable messages, or clinical records to this repository.

Run it with:

```bash
python scripts/evaluate_emotions.py --input path/to/your_test_set.jsonl --threshold 0.20
```

The script reports micro precision/recall/F1, macro F1, and exact-match accuracy. It stops without producing metrics if the transformer model cannot load and the application would otherwise use its demo fallback.
