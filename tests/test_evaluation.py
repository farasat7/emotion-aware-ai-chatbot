import pytest

from src.evaluation import compute_multilabel_metrics


def test_perfect_multilabel_predictions_score_one():
    result = compute_multilabel_metrics(
        [["joy"], ["sadness", "fear"]],
        [["joy"], ["sadness", "fear"]],
    )
    assert result["micro_f1"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["exact_match_accuracy"] == 1.0


def test_wrong_predictions_score_zero():
    result = compute_multilabel_metrics([["joy"]], [["sadness"]])
    assert result["micro_f1"] == 0.0
    assert result["exact_match_accuracy"] == 0.0


def test_mismatched_lengths_raise_error():
    with pytest.raises(ValueError):
        compute_multilabel_metrics([["joy"]], [])


def test_empty_dataset_raises_error():
    with pytest.raises(ValueError):
        compute_multilabel_metrics([], [])
