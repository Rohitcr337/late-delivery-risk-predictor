"""Classification metrics for the late-delivery model."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _arrays(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.size == 0:
        raise ValueError("y_true is empty")
    if len(np.unique(y_true)) < 2:
        raise ValueError("y_true contains only one class; metrics need both classes")
    return y_true, y_score


def pr_auc(y_true, y_score):
    """Average precision (area under the precision-recall curve)."""
    y_true, y_score = _arrays(y_true, y_score)
    return float(average_precision_score(y_true, y_score))


def roc_auc(y_true, y_score):
    """Area under the ROC curve."""
    y_true, y_score = _arrays(y_true, y_score)
    return float(roc_auc_score(y_true, y_score))


def recall_at_precision(y_true, y_score, precision):
    """Highest recall reachable at any threshold with precision >= target.

    Thresholds are evaluated at distinct score values so tied scores are
    kept together. Returns 0.0 if no threshold reaches the target precision.
    """
    y_true, y_score = _arrays(y_true, y_score)
    order = np.argsort(-y_score, kind="stable")
    ys = y_score[order]
    yt = y_true[order].astype(int)

    cum_tp = np.cumsum(yt)
    total_pos = cum_tp[-1]
    # cut positions: end of each run of equal scores (1-based counts)
    ends = np.flatnonzero(np.r_[ys[:-1] != ys[1:], True]) + 1
    precisions = cum_tp[ends - 1] / ends
    recalls = cum_tp[ends - 1] / total_pos

    ok = precisions >= precision
    return float(recalls[ok].max()) if ok.any() else 0.0


def precision_at_top_fraction(y_true, y_score, fraction):
    """Precision among the highest-scored share of rows (at least one row)."""
    y_true, y_score = _arrays(y_true, y_score)
    n = len(y_true)
    k = max(1, int(np.ceil(n * fraction)))
    top = np.argsort(-y_score, kind="stable")[:k]
    return float(np.mean(np.asarray(y_true)[top]))


def evaluate(y_true, y_score):
    """Headline metrics as a plain dict of floats."""
    y_true, y_score = _arrays(y_true, y_score)
    return {
        "base_rate": float(np.mean(np.asarray(y_true, dtype=float))),
        "pr_auc": pr_auc(y_true, y_score),
        "roc_auc": roc_auc(y_true, y_score),
        "recall_at_30pct_precision": recall_at_precision(y_true, y_score, 0.30),
        "recall_at_50pct_precision": recall_at_precision(y_true, y_score, 0.50),
        "precision_top_5pct": precision_at_top_fraction(y_true, y_score, 0.05),
    }
