"""
common.py: names of the corrections and the history-feature helpers shared by
the Sparkov and IBM loaders.

Every correction is opt-in (run_fixed.py --corrections ...). With
--corrections none (the default) none of this code runs, so the results in
outcomes_fixed/ stay reproducible from the same branch.
"""
import numpy as np

CORRECTIONS = {
    # C1: graph edges and LSTM sequences are ordered by real event time.
    "chrono_order": (
        "Sparkov: order transactions by their real date and time "
        "(trans_date_trans_time). The original sort key `timestamp` is a row "
        "number assigned after sorting by card and then time, so merchant, "
        "category and ZIP chains and the global temporal edges followed card "
        "order, not time. IBM already uses real time: no change there."),
    # C2: per-account amount features use only the account's earlier transactions.
    "causal_features": (
        "Per-account amount features are computed from the same account's "
        "EARLIER transactions only, row by row. Sparkov: amt_to_avg used the "
        "card's mean over all its transactions, including later ones. IBM: "
        "user averages were fitted on the training fold, so every validation "
        "and test user (unseen, because the split is by user) received the "
        "global training mean; train and evaluation features differed."),
    # C3: history features are computed before down-sampling.
    "presample_features": (
        "History features (Sparkov time since the card's previous "
        "transaction and the amount average; IBM user amount average) are "
        "computed on the full dataset BEFORE non-fraud down-sampling, so they "
        "describe the account's real history rather than the label-dependent "
        "down-sampled one."),
}


def parse_corrections(spec):
    """'none' | 'all' | comma list of names -> sorted tuple of names."""
    spec = (spec or "none").strip().lower()
    if spec == "none":
        return ()
    if spec == "all":
        return tuple(sorted(CORRECTIONS))
    names = tuple(sorted({s.strip() for s in spec.split(",") if s.strip()}))
    unknown = [n for n in names if n not in CORRECTIONS]
    if unknown:
        raise SystemExit(f"unknown correction(s) {unknown}; choose from {sorted(CORRECTIONS)}, 'all' or 'none'")
    return names


def _group_layout(keys, times, tiebreak):
    """Order rows by (key, time, tiebreak); return the order and, for each
    sorted row, the index of its group's first sorted row."""
    keys = np.asarray(keys); times = np.asarray(times)
    tiebreak = np.arange(len(keys)) if tiebreak is None else np.asarray(tiebreak)
    order = np.lexsort((tiebreak, times, keys))
    k = keys[order]
    new = np.ones(len(k), dtype=bool)
    if len(k) > 1:
        new[1:] = k[1:] != k[:-1]
    starts = np.flatnonzero(new)
    group_of = np.cumsum(new) - 1
    return order, starts, group_of


def prior_mean(keys, times, values, tiebreak=None):
    """Mean of `values` over the rows with the same key that come strictly
    earlier in (time, tiebreak) order. NaN where a row has no earlier row.

    Rows with equal key and time are ordered by `tiebreak` (default: row
    position), so the result is deterministic. Only earlier rows are used:
    changing any later row never changes a row's value (tested)."""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    out = np.full(n, np.nan)
    if n == 0:
        return out
    order, starts, group_of = _group_layout(keys, times, tiebreak)
    v = values[order]
    cs = np.cumsum(v)
    cs_before_group = np.concatenate([[0.0], cs])[starts][group_of]
    n_before = np.arange(n) - starts[group_of]
    prior_sum = cs - v - cs_before_group
    with np.errstate(invalid="ignore", divide="ignore"):
        pm = np.where(n_before > 0, prior_sum / np.maximum(n_before, 1), np.nan)
    out[order] = pm
    return out


def group_mean(keys, values):
    """Mean of `values` over all rows with the same key (not causal)."""
    import pandas as pd
    return pd.Series(np.asarray(values, dtype=np.float64)).groupby(np.asarray(keys)).transform("mean").to_numpy()
