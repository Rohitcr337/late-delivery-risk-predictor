import numpy as np
import pytest

from src.metrics import (
    evaluate,
    precision_at_top_fraction,
    pr_auc,
    recall_at_precision,
    roc_auc,
)


def test_perfect_ranking():
    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.2, 0.8, 0.9]  # both positives outrank both negatives
    assert pr_auc(y_true, y_score) == pytest.approx(1.0)
    assert roc_auc(y_true, y_score) == pytest.approx(1.0)
    assert precision_at_top_fraction(y_true, y_score, 0.05) == pytest.approx(1.0)


def test_random_ranking_pr_auc_equals_base_rate():
    # all scores tied: every threshold predicts the same set, so
    # average precision collapses to the base rate
    y_true = [0, 1, 0, 1, 0, 1]
    y_score = [0.5] * 6
    assert pr_auc(y_true, y_score) == pytest.approx(0.5)
    assert roc_auc(y_true, y_score) == pytest.approx(0.5)


def test_recall_at_precision():
    y_true = [1, 1, 0, 0, 0, 0]
    y_score = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]  # perfect ranking
    # top-2 threshold: precision 1.0, recall 1.0
    assert recall_at_precision(y_true, y_score, 0.5) == pytest.approx(1.0)
    assert recall_at_precision(y_true, y_score, 0.95) == pytest.approx(1.0)
    # impossible target: best achievable precision is 2/3 < 0.8 -> 0.0
    y_true2 = [0, 1, 1, 0]
    y_score2 = [0.9, 0.8, 0.7, 0.6]  # thresholds: p = 0, 0.5, 0.667, 0.5
    assert recall_at_precision(y_true2, y_score2, 0.8) == pytest.approx(0.0)
    assert recall_at_precision(y_true2, y_score2, 0.6) == pytest.approx(1.0)


def test_single_class_raises():
    with pytest.raises(ValueError):
        pr_auc([1, 1, 1], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        roc_auc([0, 0], [0.1, 0.2])
    with pytest.raises(ValueError):
        evaluate([1, 1], [0.1, 0.2])


def test_tied_scores_do_not_crash():
    y_true = [0, 1, 1, 0, 1]
    y_score = [0.5, 0.5, 0.5, 0.5, 0.5]
    assert recall_at_precision(y_true, y_score, 0.3) == pytest.approx(1.0)
    # top-1 of tied scores is arbitrary; just check it does not crash
    assert precision_at_top_fraction(y_true, y_score, 0.2) in (0.0, 1.0)


def test_evaluate_keys_and_values():
    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.2, 0.8, 0.9]
    result = evaluate(y_true, y_score)
    assert set(result) == {
        "base_rate",
        "pr_auc",
        "roc_auc",
        "recall_at_30pct_precision",
        "recall_at_50pct_precision",
        "precision_top_5pct",
    }
    assert result["base_rate"] == pytest.approx(0.5)
    assert result["pr_auc"] == pytest.approx(1.0)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert all(isinstance(v, float) for v in result.values())
