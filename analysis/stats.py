"""
stats.py — uncertainty and paired comparisons for test-set predictions.

All functions take arrays from the same test transactions (same seed -> same
split), so model comparisons are paired.
"""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)


def _metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    two = len(np.unique(y)) == 2
    return {
        "f1": f1_score(y, pred, zero_division=0),
        "prec": precision_score(y, pred, zero_division=0),
        "rec": recall_score(y, pred, zero_division=0),
        "fnr": 1 - recall_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, p) if two else np.nan,
        "ap": average_precision_score(y, p) if two else np.nan,
    }


def bootstrap_ci(y, p, thr, n_boot=1000, seed=0, alpha=0.05):
    """Percentile bootstrap CI for each metric (resampling transactions)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    point = _metrics(y, p, thr)
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        for k, v in _metrics(y[i], p[i], thr).items():
            boots[k].append(v)
    return {k: (point[k], np.nanpercentile(boots[k], 100 * alpha / 2),
                np.nanpercentile(boots[k], 100 * (1 - alpha / 2))) for k in point}


def paired_bootstrap_diff(y, p_a, thr_a, p_b, thr_b, n_boot=1000, seed=0, alpha=0.05):
    """CI for metric(B) - metric(A) on the same transactions."""
    rng = np.random.default_rng(seed)
    n = len(y)
    pa, pb = _metrics(y, p_a, thr_a), _metrics(y, p_b, thr_b)
    diffs = {k: [] for k in pa}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        ma, mb = _metrics(y[i], p_a[i], thr_a), _metrics(y[i], p_b[i], thr_b)
        for k in pa:
            diffs[k].append(mb[k] - ma[k])
    return {k: (pb[k] - pa[k], np.nanpercentile(diffs[k], 100 * alpha / 2),
                np.nanpercentile(diffs[k], 100 * (1 - alpha / 2))) for k in pa}


def mcnemar(y, pred_a, pred_b):
    """Exact McNemar test on correct/incorrect decisions of two models."""
    ca, cb = pred_a == y, pred_b == y
    b = int(np.sum(ca & ~cb))   # A right, B wrong
    c = int(np.sum(~ca & cb))   # A wrong, B right
    pval = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": pval}


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))
