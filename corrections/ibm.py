"""
ibm.py: corrected IBM loader and configuration.

The rows, their order and all original columns come from the existing
`fixes.load_and_preprocess_lowmem` (the loader behind outcomes_fixed). This
module only ADDS three row-level user-amount columns:

  user_avg_amount_c, amount_over_user_avg_c, amount_minus_user_avg_c

which replace user_avg_amount, amount_over_user_avg and amount_minus_user_avg
in DENSE_FEATURE_COLS. Unlike the originals, they are not fitted on the
training fold: every row's value comes from the user's own transactions, so
it is computed the same way for training, validation and test rows.

  causal_features     the average uses only the user's EARLIER transactions
                      (a user's first transaction gets its own amount,
                      i.e. ratio 1 and difference 0); otherwise the mean
                      over all the user's transactions
  presample_features  computed on all 24.4M transactions before down-sampling;
                      otherwise on the down-sampled rows

The original columns are still created by the model code
(add_user_spending_features) but are no longer read by the model.
"""
import numpy as np
import pandas as pd

from corrections.common import prior_mean, group_mean

AVG_COL, OVER_COL, MINUS_COL = "user_avg_amount_c", "amount_over_user_avg_c", "amount_minus_user_avg_c"
FEATURE_RENAMES = {"user_avg_amount": AVG_COL,
                   "amount_over_user_avg": OVER_COL,
                   "amount_minus_user_avg": MINUS_COL}
_FULL_COLS = ["User", "Year", "Month", "Day", "Time", "Amount"]


def time_key(year, month, day, hour, minute):
    """Same ordering as IBMFraudConfig.SORT_KEY_COLS (Year, Month, Day, hour, minute)."""
    f = lambda a: np.asarray(a, dtype=np.int64)
    return f(year) * 100_000_000 + f(month) * 1_000_000 + f(day) * 10_000 + f(hour) * 100 + f(minute)


def _parse_amount(s):
    """As utils.load_and_preprocess: strip currency symbols and commas; unparseable -> -1."""
    return pd.to_numeric(pd.Series(s).astype(str).str.replace(r"[£$€,]", "", regex=True).str.strip(),
                         errors="coerce").fillna(-1).astype("float32").to_numpy()


def _parse_hour_minute(s):
    """As utils.load_and_preprocess: '%H:%M', then a general parse; unparseable -> -1."""
    s = pd.Series(s)
    tp = pd.to_datetime(s, format="%H:%M", errors="coerce")
    bad = tp.isna()
    if bad.any():
        tp[bad] = pd.to_datetime(s[bad], errors="coerce")
    return tp.dt.hour.fillna(-1).astype(int).to_numpy(), tp.dt.minute.fillna(-1).astype(int).to_numpy()


def _num(s):
    return pd.to_numeric(pd.Series(s), errors="coerce").fillna(-1).to_numpy()


def user_amount_features(user, tkey, amount, causal, tiebreak=None):
    amount = np.asarray(amount, dtype=np.float64)
    avg = prior_mean(user, tkey, amount, tiebreak) if causal else group_mean(user, amount)
    avg = np.where(np.isnan(avg), amount, avg)          # no earlier transaction: own amount
    denom = np.where(avg == 0, 1.0, avg)                 # as the original: 0 -> 1
    return {AVG_COL: avg.astype("float32"),
            OVER_COL: (amount / denom).astype("float32"),
            MINUS_COL: (amount - avg).astype("float32")}


def sample_order(n_rows, label_is_fraud, cfg):
    """Row positions kept by fixes.load_and_preprocess_lowmem, in its output order
    (the same pandas sampling calls with the same random state)."""
    pos_mask = np.asarray(label_is_fraud, dtype=bool)
    if cfg.DOWNSAMPLE and int((~pos_mask).sum()) > int(pos_mask.sum()) * cfg.DOWNSAMPLE_RATIO:
        fraud_pos, non_pos = np.flatnonzero(pos_mask), np.flatnonzero(~pos_mask)
        n_target = len(fraud_pos) * cfg.DOWNSAMPLE_RATIO
        non_sel = pd.Series(non_pos).sample(n=n_target, random_state=cfg.SEED).to_numpy()
        combined = pd.Series(np.concatenate([fraud_pos, non_sel]))
        return combined.sample(frac=1, random_state=cfg.SEED).to_numpy()
    return np.arange(n_rows)


def _read_full_columns(path, cfg):
    """User, time and amount of every transaction in file order, plus the label."""
    import pyarrow.parquet as pq
    if str(path).lower().endswith((".parquet", ".pq")):
        names = pq.ParquetFile(path).schema_arrow.names
        want = {n.strip(): n for n in names}
        cols = [want[c] for c in _FULL_COLS + [cfg.TARGET_COL]]
        raw = pq.read_table(path, columns=cols).to_pandas()
    else:
        raw = pd.read_csv(path)
    raw.columns = [c.strip() for c in raw.columns]
    y = raw[cfg.TARGET_COL].astype(str).str.strip().str.lower()
    is_fraud = y.isin(["yes", "1", "true"]).to_numpy()
    if not (is_fraud | y.isin(["no", "0", "false"]).to_numpy()).all():
        raise ValueError("unsupported label values")
    hour, minute = _parse_hour_minute(raw["Time"])
    tkey = time_key(_num(raw["Year"]), _num(raw["Month"]), _num(raw["Day"]), hour, minute)
    return _num(raw["User"]), tkey, _parse_amount(raw["Amount"]), is_fraud


def load_and_preprocess_corrected(path, cfg, corrections):
    import fixes                                   # ibm/fixes.py (dataset folder on sys.path)
    corrections = set(corrections)
    causal = "causal_features" in corrections
    presample = "presample_features" in corrections

    df = fixes.load_and_preprocess_lowmem(path, cfg)
    if not (causal or presample):
        return df

    if presample:
        user, tkey, amount, is_fraud = _read_full_columns(path, cfg)
        order = sample_order(len(user), is_fraud, cfg)
        # validation: the recomputed row selection must match the loader's rows
        if len(order) != len(df) or not np.array_equal(user[order], df["User"].to_numpy()) \
                or not np.allclose(amount[order], df["Amount"].to_numpy(np.float32)):
            raise RuntimeError("pre-sampling features: recomputed rows do not match the loaded rows")
        feats = user_amount_features(user, tkey, amount, causal, tiebreak=np.arange(len(user)))
        for c, v in feats.items():
            df[c] = v[order]
        print(f"User amount features computed on all {len(user):,} transactions (before down-sampling)")
        del user, tkey, amount, is_fraud
    else:
        tkey = time_key(df["Year"], df["Month"], df["Day"], df["hour"], df["minute"])
        feats = user_amount_features(df["User"].to_numpy(), tkey, df["Amount"].to_numpy(), causal)
        for c, v in feats.items():
            df[c] = v
    print(f"IBM corrections: {sorted(corrections)}")
    return df


def apply_to_config(cfg, corrections):
    corrections = set(corrections)
    if corrections & {"causal_features", "presample_features"}:
        cfg.DENSE_FEATURE_COLS = [FEATURE_RENAMES.get(c, c) for c in cfg.DENSE_FEATURE_COLS]
    # chrono_order: IBM's SORT_KEY_COLS already use Year, Month, Day, hour and minute
    cfg.CORRECTIONS = tuple(sorted(corrections))
    return cfg
