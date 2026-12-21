"""
sparkov.py: corrected Sparkov loader and configuration.

`load_and_preprocess_corrected` follows sparkov/utils.load_and_preprocess line
by line (same files, same row selection, same order, same columns) and then
adds three columns:

  event_time         real transaction time in seconds (from trans_date_trans_time)
  trans_time_diff_c  minutes since the card's previous transaction
  amt_to_avg_c       amount relative to the card's average amount

How the last two are computed depends on the corrections switched on:

  presample_features  on the full 1.85M-row data before down-sampling
                      (otherwise on the down-sampled rows, as in the original)
  causal_features     the average uses only the card's earlier transactions;
                      a card's first transaction gets a ratio of 1
                      (otherwise the card's mean over all its rows, as in the original)

With neither, the `_c` columns equal the original `trans_time_diff` and
`amt_to_avg` exactly (tested). The original columns are kept unchanged, so a
corrected and an original run read the same data frame and differ only in the
columns and sort key that `apply_to_config` selects.
"""
import gc

import numpy as np
import pandas as pd

from corrections.common import prior_mean, group_mean

TIME_COL = "event_time"
GAP_COL = "trans_time_diff_c"
AMT_COL = "amt_to_avg_c"
FEATURE_RENAMES = {"trans_time_diff": GAP_COL, "amt_to_avg": AMT_COL}


def _seconds(dt):
    return ((dt - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).astype("int64")


def _time_gap_minutes(keys, t_sec):
    """Minutes since the previous row of the same key in time order; 0 for the first."""
    keys = np.asarray(keys); t_sec = np.asarray(t_sec, dtype=np.int64)
    order = np.lexsort((np.arange(len(keys)), t_sec, keys))
    k, t = keys[order], t_sec[order]
    gap = np.zeros(len(k), dtype=np.float64)
    same = np.zeros(len(k), dtype=bool)
    if len(k) > 1:
        same[1:] = k[1:] == k[:-1]
        gap[1:] = np.where(same[1:], (t[1:] - t[:-1]) / 60.0, 0.0)
    out = np.empty(len(k)); out[order] = gap
    return out


def _amount_ratio(keys, t_sec, amt, causal):
    if causal:
        denom = prior_mean(keys, t_sec, amt)
        denom = np.where(np.isnan(denom), amt, denom)     # first transaction: ratio 1
    else:
        denom = group_mean(keys, amt)
    return amt / (denom + 1e-10)


def load_and_preprocess_corrected(train_path, test_path, cfg, corrections):
    corrections = set(corrections)
    causal = "causal_features" in corrections
    presample = "presample_features" in corrections

    # ---- identical to utils.load_and_preprocess up to the down-sampling ----
    df1 = pd.read_csv(test_path)
    df2 = pd.read_csv(train_path)
    df = pd.concat([df1, df2], ignore_index=True)
    na = df.isna().sum(); na = na[na > 0]
    if len(na):
        print(f"WARNING: rows with missing values are dropped, as in the original loader: {na.to_dict()} "
              "(expected none; an extra column such as merch_zipcode is the usual cause)")
    df = df.dropna()
    del df1, df2; gc.collect()
    print(f"Combined: {len(df):,} transactions")
    if len(df) != 1_852_394 and len(df) > 100_000:
        print(f"WARNING: {len(df):,} transactions; the Sparkov dataset has 1,852,394")

    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])
    df["age"] = ((df["trans_date_trans_time"] - df["dob"]).dt.days // 365).astype("int16")
    df["hour"] = df["trans_date_trans_time"].dt.hour.astype("int8")
    df["weekday"] = df["trans_date_trans_time"].dt.weekday.astype("int8")
    df["trans_month"] = df["trans_date_trans_time"].dt.month.astype("int8")
    df["is_fraud"] = df["is_fraud"].astype("int8")
    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24.0).astype("float32")
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24.0).astype("float32")
    df["business_hours"] = ((df["hour"] >= 9) & (df["hour"] <= 17)).astype("int8")
    df[TIME_COL] = _seconds(df["trans_date_trans_time"])

    # ---- correction C3: history features on the full data, before sampling ----
    if presample:
        cc = pd.to_numeric(df["cc_num"], errors="coerce").fillna(-1).to_numpy()
        t = df[TIME_COL].to_numpy()
        df[GAP_COL] = _time_gap_minutes(cc, t).astype("float32")
        df[AMT_COL] = _amount_ratio(cc, t, df["amt"].to_numpy(np.float64), causal).astype("float32")
        print(f"History features computed on all {len(df):,} transactions (before down-sampling)")

    # ---- identical to the original from here on ----
    nonfraud_idx = df.index[df["is_fraud"] == 0]
    if 0 < len(nonfraud_idx) <= cfg.DOWNSAMPLE_NONFRAUD:
        raise ValueError(f"down-sampling would remove all {len(nonfraud_idx):,} legitimate transactions "
                         f"(DOWNSAMPLE_NONFRAUD = {cfg.DOWNSAMPLE_NONFRAUD:,}); check the input files")
    n_drop = min(len(nonfraud_idx), cfg.DOWNSAMPLE_NONFRAUD)
    drop_idx = np.random.RandomState(cfg.SEED).choice(nonfraud_idx, size=n_drop, replace=False)
    df = df.drop(drop_idx).reset_index(drop=True)
    print(f"After downsample: {len(df):,} rows (fraud rate: {df['is_fraud'].mean():.4f})")

    cols_to_drop = ["Unnamed: 0", "first", "last", "street", "trans_num", "dob"]
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    df = df.sort_values(["cc_num", "trans_date_trans_time"]).reset_index(drop=True)
    df["timestamp"] = np.arange(len(df), dtype=np.int64)

    df["trans_time_diff"] = (
        df.groupby("cc_num")["trans_date_trans_time"]
        .diff().dt.total_seconds().div(60).fillna(0).astype("float32"))

    if all(c in df.columns for c in ["lat", "long", "merch_lat", "merch_long"]):
        df["distance"] = np.sqrt(
            (df["lat"] - df["merch_lat"]) ** 2 +
            (df["long"] - df["merch_long"]) ** 2).astype("float32")

    if "cc_num" in df.columns and "amt" in df.columns:
        cc_avg = df.groupby("cc_num")["amt"].transform("mean")
        df["amt_to_avg"] = (df["amt"] / (cc_avg + 1e-10)).astype("float32")

    # ---- history features on the down-sampled rows (C3 off) ----
    if not presample:
        df[GAP_COL] = df["trans_time_diff"].astype("float32")
        if causal:
            cc = pd.to_numeric(df["cc_num"], errors="coerce").fillna(-1).to_numpy()
            df[AMT_COL] = _amount_ratio(cc, df[TIME_COL].to_numpy(),
                                        df["amt"].to_numpy(np.float64), True).astype("float32")
        else:
            df[AMT_COL] = df["amt_to_avg"].astype("float32")

    df["cc_num"] = pd.to_numeric(df["cc_num"], errors="coerce").fillna(-1)
    df = df.drop(columns=["trans_date_trans_time"], errors="ignore")
    print(f"Final shape: {df.shape} | corrections: {sorted(corrections) or 'none'}")
    gc.collect()
    return df


def apply_to_config(cfg, corrections):
    """Point the configuration at the corrected columns and sort key."""
    corrections = set(corrections)
    if "chrono_order" in corrections:
        cfg.SORT_KEY_COLS = {TIME_COL: 1}
    cfg.NUMERICAL_COLS = [FEATURE_RENAMES.get(c, c) for c in cfg.NUMERICAL_COLS]
    cfg.CORRECTIONS = tuple(sorted(corrections))
    return cfg
