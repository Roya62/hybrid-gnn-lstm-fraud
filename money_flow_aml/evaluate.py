"""evaluate.py: metrics, recall by laundering typology and paired cluster bootstrap.

Bootstrap: transactions of the same sender account are not independent, so the
bootstrap resamples sender accounts (clusters), not transactions, using Poisson(1)
cluster weights. Both models are evaluated on the same resamples (paired), at the
thresholds fixed on validation.
"""
import numpy as np

from train import best_f1_threshold, pr_auc


def metrics_at(y, p, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return {"f1": 2 * prec * rec / max(1e-12, prec + rec), "precision": prec, "recall": rec,
            "pr_auc": pr_auc(y, p), "threshold": thr}


def evaluate_run(p_va, p_te, y_va, y_te, typ_te, cfg):
    thr = best_f1_threshold(y_va, p_va)
    m = metrics_at(y_te, p_te, thr)
    det = p_te >= thr
    rec = {}
    for t in cfg.TYPOLOGY_ORDER:
        mask = (typ_te == t) & (y_te == 1)
        rec[t] = float(det[mask].mean()) if mask.any() else float("nan")
    for name, group in (("hub_typologies", cfg.HUB_TYPOLOGIES), ("multi_hop_typologies", cfg.MULTI_HOP_TYPOLOGIES)):
        mask = np.isin(typ_te, group) & (y_te == 1)
        rec[name] = float(det[mask].mean()) if mask.any() else float("nan")
    m["typology_recall"] = rec
    m["detected"] = det
    return m


def _f1(tp, fp, fn):
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)


def paired_bootstrap(det_a, det_b, y, cluster, n_boot=1000, seed=0):
    """F1(a) - F1(b) with a 95 per cent interval from a paired cluster bootstrap."""
    _, inv = np.unique(cluster, return_inverse=True)
    C = inv.max() + 1

    def counts(det):
        return [np.bincount(inv, weights=v.astype(float), minlength=C)
                for v in (det & (y == 1), det & (y == 0), ~det & (y == 1))]
    (ta, fa, na), (tb, fb, nb) = counts(det_a), counts(det_b)
    keep = (ta + fa + na + tb + fb + nb) > 0
    ta, fa, na, tb, fb, nb = [v[keep] for v in (ta, fa, na, tb, fb, nb)]
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for i in range(n_boot):
        w = rng.poisson(1.0, size=len(ta))
        d[i] = _f1(w @ ta, w @ fa, w @ na) - _f1(w @ tb, w @ fb, w @ nb)
    point = _f1(ta.sum(), fa.sum(), na.sum()) - _f1(tb.sum(), fb.sum(), nb.sum())
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(point), float(lo), float(hi)
