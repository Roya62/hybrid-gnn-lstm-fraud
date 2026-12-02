"""
data.py: loading, typology matching, chronological split and features.

Adapted from the earlier AML typology code (aml_typology/data.py) without
changes to the protocol, so both studies prepare the data identically.

IBM AML file format (Kaggle: ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
  <name>_Trans.csv     Timestamp, From Bank, Account, To Bank, Account,
                       Amount Received, Receiving Currency, Amount Paid,
                       Payment Currency, Payment Format, Is Laundering
  <name>_Patterns.txt  blocks of the form
                       BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out
                       2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1
                       ...
                       END LAUNDERING ATTEMPT - FAN-OUT
"""
import os
import re
import json
import numpy as np
import pandas as pd

TRANS_COLS = ["Timestamp", "From Bank", "From Account", "To Bank", "To Account",
              "Amount Received", "Receiving Currency", "Amount Paid",
              "Payment Currency", "Payment Format", "Is Laundering"]


# =============================================================================
#  STEP 1 — LOAD, MATCH TYPOLOGIES, QUALITY CHECKS
# =============================================================================
def _norm_bank(x):
    return pd.to_numeric(pd.Series(x).astype(str).str.strip(), errors="coerce").fillna(-1).astype(np.int64).values


def _norm_acct(x):
    return pd.Series(x).astype(str).str.strip().str.upper().values


def load_transactions(path):
    head = pd.read_csv(path, nrows=0)
    if len(head.columns) != 11:
        raise ValueError(f"Expected 11 columns in {path}, found {len(head.columns)}: {list(head.columns)}")
    dtypes = {"Timestamp": str, "From Bank": np.int64, "From Account": str, "To Bank": np.int64,
              "To Account": str, "Amount Received": np.float64, "Receiving Currency": "category",
              "Amount Paid": np.float64, "Payment Currency": "category", "Payment Format": "category",
              "Is Laundering": np.int8}
    df = pd.read_csv(path, header=0, names=TRANS_COLS, dtype=dtypes)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"].str.strip(), format="%Y/%m/%d %H:%M")
    df["From Account"], df["To Account"] = _norm_acct(df["From Account"]), _norm_acct(df["To Account"])
    return df


def parse_patterns(path):
    """Returns one row per transaction listed in the pattern file, with its
    typology and an attempt id."""
    rows, typ, attempt = [], None, -1
    begin = re.compile(r"BEGIN LAUNDERING ATTEMPT\s*-\s*([A-Z\- ]+?)\s*(?::|$)")
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = begin.search(line)
            if m:
                typ = m.group(1).strip().replace(" ", "-"); attempt += 1; continue
            if line.startswith("END LAUNDERING ATTEMPT"):
                typ = None; continue
            parts = line.split(",")
            if typ is not None and len(parts) == 11:
                rows.append(parts + [typ, attempt])
    pat = pd.DataFrame(rows, columns=TRANS_COLS + ["typology", "attempt_id"])
    pat["Timestamp"] = pd.to_datetime(pat["Timestamp"].str.strip(), format="%Y/%m/%d %H:%M")
    pat["From Bank"], pat["To Bank"] = _norm_bank(pat["From Bank"]), _norm_bank(pat["To Bank"])
    pat["From Account"], pat["To Account"] = _norm_acct(pat["From Account"]), _norm_acct(pat["To Account"])
    pat["Amount Paid"] = pd.to_numeric(pat["Amount Paid"], errors="coerce")
    for c in ["Payment Currency", "Payment Format"]:
        pat[c] = pat[c].astype(str).str.strip()
    return pat


KEY = ["Timestamp", "From Bank", "From Account", "To Bank", "To Account",
       "amt_key", "Payment Currency", "Payment Format"]


def match_typologies(df, pat):
    """Adds `typology` and `attempt_id` to df. Laundering rows with no
    pattern entry get typology UNATTRIBUTED; legitimate rows get NONE."""
    df = df.copy(); pat = pat.copy()
    df["amt_key"] = df["Amount Paid"].round(2); pat["amt_key"] = pat["Amount Paid"].round(2)
    p = pat.drop_duplicates(subset=KEY)[KEY + ["typology", "attempt_id"]]
    n_dup_pat = len(pat) - len(p)
    df["_row"] = np.arange(len(df))
    merged = df[KEY + ["_row"]].merge(p, on=KEY, how="inner")
    merged = merged.drop_duplicates("_row")
    df["typology"] = "NONE"; df["attempt_id"] = -1
    df.loc[merged["_row"].values, "typology"] = merged["typology"].values
    df.loc[merged["_row"].values, "attempt_id"] = merged["attempt_id"].values
    laund = df["Is Laundering"] == 1
    df.loc[laund & (df["typology"] == "NONE"), "typology"] = "UNATTRIBUTED"
    report = {
        "pattern_transactions": int(len(pat)),
        "pattern_duplicates_ignored": int(n_dup_pat),
        "pattern_transactions_matched": int(len(merged)),
        "match_rate_pct": round(100 * len(merged) / max(1, len(p)), 2),
        "matched_to_non_laundering_rows": int((df.loc[merged["_row"].values, "Is Laundering"] == 0).sum()),
        "laundering_rows": int(laund.sum()),
        "laundering_with_typology": int((laund & ~df["typology"].isin(["NONE", "UNATTRIBUTED"])).sum()),
        "laundering_unattributed": int((df["typology"] == "UNATTRIBUTED").sum()),
    }
    # a pattern row matched to a legitimate transaction would be a matching error;
    # keep the label from the transaction file and mark typology NONE
    bad = (df["Is Laundering"] == 0) & ~df["typology"].isin(["NONE"])
    df.loc[bad, "typology"] = "NONE"; df.loc[bad, "attempt_id"] = -1
    return df.drop(columns=["amt_key", "_row"]), report


def quality_report(df):
    dup_mask = df.duplicated(subset=TRANS_COLS, keep="first")
    return {
        "rows": int(len(df)),
        "missing_values": {c: int(v) for c, v in df[TRANS_COLS].isna().sum().items() if v > 0},
        "exact_duplicate_rows": int(dup_mask.sum()),
        "exact_duplicates_laundering": int((dup_mask & (df["Is Laundering"] == 1)).sum()),
        "time_range": [str(df["Timestamp"].min()), str(df["Timestamp"].max())],
        "self_transactions": int(((df["From Bank"] == df["To Bank"]) & (df["From Account"] == df["To Account"])).sum()),
    }


def prepare_dataset(name, cfg, verbose=True):
    """Step 1 for one dataset. Returns the cleaned frame and a report dict;
    also saves the report and typology counts to OUT_DIR/<name>/step1_*."""
    tpath = os.path.join(cfg.DATA_DIR, name + cfg.TRANS_SUFFIX)
    ppath = os.path.join(cfg.DATA_DIR, name + cfg.PATTERNS_SUFFIX)
    df = load_transactions(tpath)
    q = quality_report(df)
    if cfg.DROP_EXACT_DUPLICATES and q["exact_duplicate_rows"]:
        df = df.drop_duplicates(subset=TRANS_COLS, keep="first").reset_index(drop=True)
    df = df.dropna(subset=["Timestamp", "Amount Paid", "Amount Received"]).reset_index(drop=True)
    pat = parse_patterns(ppath)
    df, m = match_typologies(df, pat)
    df = df.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)

    acct = pd.Index(np.concatenate([df["From Bank"].astype(str) + "_" + df["From Account"],
                                    df["To Bank"].astype(str) + "_" + df["To Account"]]))
    codes, uniques = pd.factorize(acct)
    df["src"] = codes[:len(df)].astype(np.int64); df["dst"] = codes[len(df):].astype(np.int64)
    del acct, codes
    # account strings are no longer needed once accounts are numbered; dropping them saves memory
    df = df.drop(columns=["From Account", "To Account"])
    for c in ["Payment Currency", "Receiving Currency", "Payment Format"]:
        df[c] = df[c].astype("category")

    typ_counts = (df.loc[df["Is Laundering"] == 1, "typology"].value_counts()
                  .rename_axis("typology").reset_index(name="laundering_transactions"))
    stats = {"dataset": name, "transactions": int(len(df)), "accounts": int(len(uniques)),
             "laundering": int(df["Is Laundering"].sum()),
             "illicit_rate_pct": round(100 * df["Is Laundering"].mean(), 4)}
    report = {"stats": stats, "quality": q, "typology_matching": m,
              "pattern_attempts_by_typology": pat.groupby("typology")["attempt_id"].nunique().to_dict()}
    out = os.path.join(cfg.OUT_DIR, name); os.makedirs(out, exist_ok=True)
    json.dump(report, open(os.path.join(out, "step1_report.json"), "w"), indent=2, default=str)
    typ_counts.to_csv(os.path.join(out, "step1_typology_counts.csv"), index=False)
    if verbose:
        print(f"\n=== {name} ===")
        print(json.dumps(report, indent=2, default=str))
        print(typ_counts.to_string(index=False))
    return df, report


# =============================================================================
#  STEP 2 — CHRONOLOGICAL SPLIT AND FEATURES (fitted on training rows only)
# =============================================================================
CAT_COLS = ["Payment Currency", "Receiving Currency", "Payment Format"]
NUM_NAMES = ["log_amt_paid", "log_amt_recv", "log_fx_ratio", "hour_sin", "hour_cos",
             "dow_sin", "dow_cos", "same_bank", "self_txn", "same_currency"]


def chronological_split(df, cfg):
    n = len(df); a = int(round(cfg.SPLIT[0] * n)); b = int(round((cfg.SPLIT[0] + cfg.SPLIT[1]) * n))
    split = np.zeros(n, dtype=np.int8); split[a:b] = 1; split[b:] = 2
    return split   # 0 train, 1 val, 2 test (df is already sorted by time)


def raw_numeric(df):
    t = df["Timestamp"]
    h = t.dt.hour + t.dt.minute / 60.0; d = t.dt.dayofweek
    paid, recv = df["Amount Paid"].clip(lower=0), df["Amount Received"].clip(lower=0)
    X = np.stack([
        np.log1p(paid), np.log1p(recv), np.log1p(recv) - np.log1p(paid),
        np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24), np.sin(2*np.pi*d/7), np.cos(2*np.pi*d/7),
        (df["From Bank"] == df["To Bank"]).astype(float),
        (df["src"] == df["dst"]).astype(float),
        (df["Payment Currency"].astype(str) == df["Receiving Currency"].astype(str)).astype(float),
    ], axis=1).astype(np.float32)
    return X


class Features:
    """Encodes categorical columns and scales numeric ones, fitted on train rows."""
    def fit(self, df, train_mask):
        self.cat_maps = {c: {v: i + 1 for i, v in enumerate(sorted(df.loc[train_mask, c].astype(str).unique()))}
                         for c in CAT_COLS}  # 0 = unseen
        X = raw_numeric(df)
        self.mu = X[train_mask].mean(0); self.sd = X[train_mask].std(0) + 1e-6
        self.cardinalities = [len(self.cat_maps[c]) + 1 for c in CAT_COLS]
        return self

    def transform(self, df):
        Xn = (raw_numeric(df) - self.mu) / self.sd
        Xc = np.stack([df[c].astype(str).map(self.cat_maps[c]).fillna(0).astype(np.int64).values for c in CAT_COLS], 1)
        return Xn.astype(np.float32), Xc


def day_index(df, cfg):
    t0 = df["Timestamp"].min().normalize()
    hours = (df["Timestamp"] - t0) / pd.Timedelta(hours=1)
    return np.floor(hours.values / cfg.DAY_HOURS).astype(np.int64), t0


def minutes(df):
    return ((df["Timestamp"] - pd.Timestamp(0)) / pd.Timedelta(minutes=1)).values.astype(np.int64)


def build_bundle(df, cfg):
    """Everything the models need, as numpy arrays aligned with df rows."""
    split = chronological_split(df, cfg)
    feats = Features().fit(df, split == 0)
    Xn, Xc = feats.transform(df)
    day, t0 = day_index(df, cfg)
    return {
        "Xn": Xn, "Xc": Xc, "y": df["Is Laundering"].values.astype(np.float32),
        "split": split, "day": day, "t_min": minutes(df),
        "src": df["src"].values, "dst": df["dst"].values,
        "n_nodes": int(max(df["src"].max(), df["dst"].max()) + 1),
        "typology": df["typology"].values, "cardinalities": feats.cardinalities,
        "day_end_min": ((t0 - pd.Timestamp(0)) / pd.Timedelta(minutes=1)
                        + (np.arange(day.max() + 2) + 1) * cfg.DAY_HOURS * 60).astype(np.int64) - 1,
    }
