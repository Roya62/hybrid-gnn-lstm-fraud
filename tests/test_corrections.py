"""Checks for the implementation corrections (corrections/, run_fixed.py --corrections).

  python tests/test_corrections.py            # unit and integration checks (CPU, about a minute)
  python tests/test_corrections.py --smoke    # also runs run_fixed.py --quick end to end on synthetic data

Every check uses small synthetic datasets with the real column layout, so no
data download is needed. Each check states what it proves:
  * with no correction switched on, the corrected loaders return exactly the
    original data (the original code path is unchanged);
  * each correction changes only what it is meant to change;
  * the original bug is present in the original code path (so the check would
    fail if the correction did nothing).
"""
import importlib
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from corrections.common import prior_mean, parse_corrections, CORRECTIONS  # noqa: E402

_DATASET_MODULES = ["config", "utils", "fixes", "gatv2_model", "lstm_gat_sequential_model",
                    "lstm_gat_parallel_model", "lstm_only_model"]


def use_dataset(name):
    """Make `import config/utils/fixes` resolve to <repo>/<name>/ (as run_fixed.py does)."""
    for m in _DATASET_MODULES:
        sys.modules.pop(m, None)
    for d in ("ibm", "sparkov"):
        p = os.path.join(REPO, d)
        while p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, os.path.join(REPO, name))
    return importlib.import_module("utils")


# ---------------------------------------------------------------------------
#  common helpers
# ---------------------------------------------------------------------------
def check_prior_mean():
    rng = np.random.default_rng(0)
    n = 400
    keys = rng.integers(0, 12, n); times = rng.integers(0, 50, n); vals = rng.normal(50, 20, n)
    got = prior_mean(keys, times, vals)
    for i in range(n):            # brute force: same key, earlier (time, row) position
        m = (keys == keys[i]) & ((times < times[i]) | ((times == times[i]) & (np.arange(n) < i)))
        exp = vals[m].mean() if m.any() else np.nan
        assert (np.isnan(exp) and np.isnan(got[i])) or abs(exp - got[i]) < 1e-9, i
    # no look-ahead: changing the values of the latest transactions changes no earlier row
    late = times >= 40
    vals2 = vals.copy(); vals2[late] += 1000
    got2 = prior_mean(keys, times, vals2)
    early = times < 40
    assert np.allclose(got[early], got2[early], equal_nan=True)
    assert parse_corrections("none") == () and parse_corrections("all") == tuple(sorted(CORRECTIONS))
    assert parse_corrections("causal_features, chrono_order") == ("causal_features", "chrono_order")
    try:
        parse_corrections("bogus"); raise AssertionError("unknown name accepted")
    except SystemExit:
        pass
    print("prior_mean: equals brute force, uses earlier rows only; correction names parsed; OK")


# ---------------------------------------------------------------------------
#  Sparkov
# ---------------------------------------------------------------------------
def make_sparkov(folder, seed=0, n_cards=40):
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2019-01-01").value // 10**9
    all_secs = rng.choice(np.arange(0, 3 * 10**7), size=n_cards * 120, replace=False)   # unique times
    k = 0
    for c in range(n_cards):
        cc = 4_000_000_000_000 + c * 7919
        n = int(rng.integers(40, 110))
        secs = np.sort(all_secs[k:k + n]); k += n
        fraud = np.zeros(n, dtype=int)
        if c % 3 == 0:                                     # a fraud burst on every third card
            s = int(rng.integers(n // 2, n - 6)); fraud[s:s + int(rng.integers(2, 6))] = 1
        for j in range(n):
            rows.append({
                "trans_date_trans_time": pd.Timestamp(t0 + int(secs[j]), unit="s").strftime("%Y-%m-%d %H:%M:%S"),
                "cc_num": cc, "merchant": f"fraud_m{int(rng.integers(0, 25))}",
                "category": ["grocery_pos", "gas_transport", "shopping_net", "misc_net"][int(rng.integers(0, 4))],
                "amt": round(float(rng.gamma(2, 40) * (6 if fraud[j] else 1)), 2),
                "first": "A", "last": "B", "gender": "FM"[c % 2], "street": "s",
                "city": f"city{c % 7}", "state": ["NY", "CA", "TX"][c % 3], "zip": 10000 + c % 11,
                "lat": 40 + c * 0.01, "long": -70 - c * 0.01, "city_pop": 1000 + c, "job": f"job{c % 5}",
                "dob": "1980-05-0%d" % (1 + c % 9), "trans_num": f"t{c}_{j}", "unix_time": int(t0 + int(secs[j]) - 10**8),
                "merch_lat": 40.5, "merch_long": -70.5, "is_fraud": int(fraud[j])})
    df = pd.DataFrame(rows)
    df.insert(0, "Unnamed: 0", np.arange(len(df)))
    cut = pd.to_datetime(df["trans_date_trans_time"]).quantile(0.7)
    early = pd.to_datetime(df["trans_date_trans_time"]) <= cut
    df[early].to_csv(os.path.join(folder, "fraudTrain.csv"), index=False)
    df[~early].to_csv(os.path.join(folder, "fraudTest.csv"), index=False)
    return df


def _sparkov_cfg(n_drop):
    cfg = importlib.import_module("config").CardFraudConfig()
    cfg.DOWNSAMPLE_NONFRAUD = n_drop
    return cfg


def check_sparkov(folder):
    utils = use_dataset("sparkov")
    corr = importlib.import_module("corrections.sparkov")
    raw = make_sparkov(folder)
    n_drop = int((raw.is_fraud == 0).sum() * 0.7)
    tr, te = os.path.join(folder, "fraudTrain.csv"), os.path.join(folder, "fraudTest.csv")
    extra = [corr.TIME_COL, corr.GAP_COL, corr.AMT_COL]

    orig = utils.load_and_preprocess(train_path=tr, test_path=te, cfg=_sparkov_cfg(n_drop))

    # 1. nothing switched on: the original data, column for column
    c0 = corr.load_and_preprocess_corrected(tr, te, _sparkov_cfg(n_drop), ())
    assert_frame_equal(orig, c0.drop(columns=extra))
    assert np.array_equal(c0[corr.GAP_COL].to_numpy(), orig["trans_time_diff"].to_numpy())
    assert np.array_equal(c0[corr.AMT_COL].to_numpy(), orig["amt_to_avg"].to_numpy())
    print("sparkov: no corrections -> identical to the original loader; OK")

    # full (pre-sampling) history of every card, for brute-force references
    full = pd.concat([pd.read_csv(te), pd.read_csv(tr)], ignore_index=True).dropna()
    full["t"] = (pd.to_datetime(full["trans_date_trans_time"]) - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    hist = {cc: g.sort_values("t") for cc, g in full.groupby("cc_num")}

    def ref_full(row):
        g = hist[row.cc_num]; earlier = g[g.t < row.event_time]
        gap = (row.event_time - earlier.t.iloc[-1]) / 60.0 if len(earlier) else 0.0
        avg = earlier.amt.mean() if len(earlier) else row.amt
        return gap, row.amt / (avg + 1e-10)

    # 2. all corrections: same rows and original columns; history features from the full data, causal
    ca = corr.load_and_preprocess_corrected(tr, te, _sparkov_cfg(n_drop), parse_corrections("all"))
    assert_frame_equal(orig, ca.drop(columns=extra))
    for row in ca.itertuples():
        gap, ratio = ref_full(row)
        assert np.isclose(getattr(row, corr.GAP_COL), gap, rtol=1e-6, atol=1e-3), ("gap", row.Index)  # float32
        assert abs(getattr(row, corr.AMT_COL) - ratio) < 1e-4 * max(1, ratio), ("ratio", row.Index)
    # the original time gap is distorted by down-sampling: here it differs from the real gap
    assert (np.abs(ca["trans_time_diff"] - ca[corr.GAP_COL]) > 1e-3).mean() > 0.2
    # the original average looks ahead: it differs from the causal one
    assert (np.abs(ca["amt_to_avg"] - ca[corr.AMT_COL]) > 1e-3).mean() > 0.5
    print("sparkov: presample+causal -> same rows; gap and amount ratio equal the real card history "
          "(earlier transactions only); original columns shown to differ; OK")

    # 3. causal only: earlier transactions among the down-sampled rows
    cc_ = corr.load_and_preprocess_corrected(tr, te, _sparkov_cfg(n_drop), ("causal_features",))
    assert np.array_equal(cc_[corr.GAP_COL].to_numpy(), orig["trans_time_diff"].to_numpy())
    for cc, g in cc_.groupby("cc_num"):
        g = g.sort_values(corr.TIME_COL)
        prev = g["amt"].expanding().mean().shift(1).fillna(g["amt"])
        assert np.allclose(g[corr.AMT_COL], g["amt"] / (prev + 1e-10), rtol=1e-5)
    print("sparkov: causal only -> amount ratio uses earlier down-sampled rows only; gap unchanged; OK")

    # 4. chrono_order: relation chains and global edges follow real time
    fixes = importlib.import_module("fixes")
    cfg_o = fixes.CardFraudConfigFixed()
    cfg_c = corr.apply_to_config(fixes.CardFraudConfigFixed(), ("chrono_order",))
    assert cfg_c.SORT_KEY_COLS == {corr.TIME_COL: 1}
    df = ca

    def expected_edges(cfg, time_col):
        t = df[time_col].to_numpy(); e = set()
        for spec in cfg.MULTI_REL_SPECS:
            for _, idx in df.groupby(spec["col"]).groups.items():
                idx = np.asarray(sorted(idx, key=lambda i: t[i]))
                assert spec["max_group_size"] is None or len(idx) <= spec["max_group_size"]
                for s in range(1, spec["k"] + 1):
                    for a, b in zip(idx[:-s], idx[s:]):
                        e |= {(int(a), int(b)), (int(b), int(a))}
        order = np.argsort(t, kind="mergesort")
        for s in range(1, cfg.GLOBAL_TIME_K + 1):
            for a, b in zip(order[:-s], order[s:]):
                e |= {(int(a), int(b)), (int(b), int(a))}
        return e

    chrono = expected_edges(cfg_c, corr.TIME_COL)
    assert utils._build_multi_relation_edges(df, cfg_c) == chrono
    got_o = utils._build_multi_relation_edges(df, cfg_o)
    assert got_o == expected_edges(cfg_o, "timestamp") and got_o != chrono   # the original bug
    # within a card the order was already chronological: intra-group edges and LSTM sequences unchanged
    n = len(df)
    num = np.zeros((n, 2), np.float32); num[:, 0] = df["amt"]; num[:, 1] = df["hour"]
    cat = np.zeros((n, 1), np.int64)
    np.random.seed(0); e_o = utils._build_intra_group_edges(df, cat, num, cfg_o)
    np.random.seed(0); e_c = utils._build_intra_group_edges(df, cat, num, cfg_c)
    assert e_o == e_c
    seq = importlib.import_module("lstm_gat_sequential_model")
    assert seq._build_seq_indices(df, cfg_o) == seq._build_seq_indices(df, cfg_c)
    t = df[corr.TIME_COL].to_numpy()
    for g in seq._build_seq_indices(df, cfg_c):
        assert np.all(np.diff(t[g]) > 0)
    print("sparkov: chrono_order -> merchant/category/zip chains and global edges follow real time "
          "(original shown to differ); intra-group edges and LSTM sequences unchanged; OK")

    # 5. configuration: the model reads the corrected columns
    cfg_all = corr.apply_to_config(fixes.CardFraudConfigFixed(), parse_corrections("all"))
    assert corr.GAP_COL in cfg_all.NUMERICAL_COLS and corr.AMT_COL in cfg_all.NUMERICAL_COLS
    assert "amt_to_avg" not in cfg_all.NUMERICAL_COLS and "trans_time_diff" not in cfg_all.NUMERICAL_COLS
    assert len(cfg_all.NUMERICAL_COLS) == len(fixes.CardFraudConfigFixed().NUMERICAL_COLS)
    assert fixes.CardFraudConfigFixed().SORT_KEY_COLS == {"timestamp": 1}       # class left untouched
    print("sparkov: corrected configuration reads the corrected columns; original class untouched; OK")


# ---------------------------------------------------------------------------
#  IBM
# ---------------------------------------------------------------------------
def make_ibm(path, seed=0, n_users=30):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        for card in range(int(rng.integers(1, 4))):
            n = int(rng.integers(60, 160))
            days = np.sort(rng.integers(0, 3 * 365, n))
            fraud = np.zeros(n, dtype=int)
            if (u + card) % 4 == 0:
                s = int(rng.integers(n // 2, n - 4)); fraud[s:s + int(rng.integers(1, 4))] = 1
            for j in range(n):
                d = pd.Timestamp("2015-01-01") + pd.Timedelta(days=int(days[j]))
                rows.append({"User": u, "Card": card, "Year": d.year, "Month": d.month, "Day": d.day,
                             "Time": f"{int(rng.integers(0, 24)):02d}:{int(rng.integers(0, 60)):02d}",
                             "Amount": f"${rng.gamma(2, 30) * (5 if fraud[j] else 1):.2f}",
                             "Use Chip": ["Swipe Transaction", "Chip Transaction"][j % 2],
                             "Merchant Name": int(rng.integers(0, 40)), "Merchant City": f"c{u % 6}",
                             "Merchant State": ["NY", "CA"][u % 2], "Zip": 10000.0 + u,
                             "MCC": int(rng.choice([5411, 5812, 5912])), "Errors?": None,
                             "Is Fraud?": "Yes" if fraud[j] else "No"})
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return df


def check_ibm(folder):
    utils = use_dataset("ibm")
    fixes = importlib.import_module("fixes")
    corr = importlib.import_module("corrections.ibm")
    path = os.path.join(folder, "ibm.parquet")
    make_ibm(path)
    cfg = importlib.import_module("config").IBMFraudConfig()
    new = [corr.AVG_COL, corr.OVER_COL, corr.MINUS_COL]

    orig = fixes.load_and_preprocess_lowmem(path, cfg)
    assert orig[cfg.TARGET_COL].mean() > 0.08          # down-sampling took place

    # 1. nothing switched on: the original loader's output
    assert_frame_equal(orig, corr.load_and_preprocess_corrected(path, cfg, ()))
    print("ibm: no corrections -> identical to the original loader; OK")

    # 2. all corrections: same rows; user features from the user's earlier transactions in the full file
    ca = corr.load_and_preprocess_corrected(path, cfg, parse_corrections("all"))
    assert_frame_equal(orig, ca.drop(columns=new))
    full = pd.read_parquet(path)
    full["amt"] = full["Amount"].str.replace("$", "", regex=False).astype(float)
    hh = full["Time"].str.slice(0, 2).astype(int); mm = full["Time"].str.slice(3, 5).astype(int)
    full["tk"] = corr.time_key(full.Year, full.Month, full.Day, hh, mm)
    full["pos"] = np.arange(len(full))
    exp = np.empty(len(full))
    for _, g in full.groupby("User"):
        g = g.sort_values(["tk", "pos"])
        exp[g.pos.to_numpy()] = g.amt.expanding().mean().shift(1).fillna(g.amt).to_numpy()
    order = corr.sample_order(len(full), (full["Is Fraud?"] == "Yes").to_numpy(), cfg)
    assert np.allclose(ca[corr.AVG_COL], exp[order], rtol=1e-5)
    assert np.allclose(ca[corr.MINUS_COL], ca["Amount"] - ca[corr.AVG_COL], atol=1e-2)
    print("ibm: presample+causal -> same rows; user average = mean of the user's earlier "
          "transactions in the full file; OK")

    # 3. the original bug: with a user-wise split, every test row gets the same (global) user average
    dev, test = utils.split_groups_holdout(ca, cfg.GROUP_KEY, cfg.TARGET_COL, seed=42)
    assert not set(dev.User) & set(test.User)
    _, test_o, _, _ = utils.add_user_spending_features(dev, test)
    assert test_o["user_avg_amount"].nunique() == 1
    assert dev.pipe(lambda d: utils.add_user_spending_features(d)[0])["user_avg_amount"].nunique() > 1
    # corrected: row-level values, not constant on test, and independent of the split
    assert test[corr.AVG_COL].nunique() > 10
    cc_ = corr.load_and_preprocess_corrected(path, cfg, ("causal_features",))
    dev_c, test_c = utils.split_groups_holdout(cc_, cfg.GROUP_KEY, cfg.TARGET_COL, seed=42)
    tk = lambda d: corr.time_key(d.Year, d.Month, d.Day, d.hour, d.minute)
    alone = corr.user_amount_features(test_c.User.to_numpy(), tk(test_c), test_c.Amount.to_numpy(), True)
    assert np.allclose(alone[corr.AVG_COL], test_c[corr.AVG_COL])   # same value whichever split a user is in
    print("ibm: original user averages are constant on the test users (bug shown); corrected ones are "
          "row-level and the same whichever split a row falls in; OK")

    # 4. configuration: the model reads the corrected columns
    cfg_c = corr.apply_to_config(fixes.IBMFraudConfigFixed(), parse_corrections("all"))
    prep = utils.FoldPreprocessor(cfg_c).fit(utils.add_user_spending_features(fixes.add_card_uid(dev))[0])
    assert set(new) <= set(prep.dense_feature_cols)
    assert not {"user_avg_amount", "amount_over_user_avg", "amount_minus_user_avg"} & set(prep.dense_feature_cols)
    assert len(prep.dense_feature_cols) == len(cfg.DENSE_FEATURE_COLS)
    assert cfg_c.SORT_KEY_COLS == cfg.SORT_KEY_COLS                       # IBM order was already real time
    print("ibm: corrected configuration reads the corrected columns; sort key unchanged; OK")


# ---------------------------------------------------------------------------
#  run_fixed.py guards and optional end-to-end smoke test
# ---------------------------------------------------------------------------
def _run(args):
    return subprocess.run([sys.executable, os.path.join(REPO, "run_fixed.py")] + args,
                          capture_output=True, text=True, cwd=REPO)


def check_guards(folder):
    base = ["--dataset", "sparkov", "--data", folder]
    for extra, msg in ([["--corrections", "all", "--outdir", "outcomes_fixed"], "must not write into outcomes_fixed"],
                       [["--corrections", "all", "--outdir", "outcomes_cost"], "contains 'corrected'"],
                       [["--corrections", "bogus"], "unknown correction"],
                       [["--corrections", "all", "--models", "account"], "transaction-level"]):
        r = _run(base + extra)
        assert r.returncode != 0 and msg in (r.stderr + r.stdout), (extra, r.stderr[-500:])
    print("run_fixed: corrected runs can never write into the original result folders; OK")


def smoke(folder):
    raw = pd.concat([pd.read_csv(os.path.join(folder, f)) for f in ("fraudTrain.csv", "fraudTest.csv")])
    n_drop = str(int((raw.is_fraud == 0).sum() * 0.7))      # the real 1.8M would drop every synthetic row
    for ds, data, extra in (("sparkov", folder, ["--downsample-nonfraud", n_drop]),
                            ("ibm", os.path.join(folder, "ibm.parquet"), [])):
        r = _run(["--dataset", ds, "--data", data, "--corrections", "all", "--quick", "--n-boot", "50",
                  "--models", "baseline,seq,par,lstm_only", "--strategies", "intra_group", "--seeds", "42"] + extra)
        assert r.returncode == 0, r.stderr[-3000:]
        out = os.path.join(REPO, "outcomes_corrected_quick", ds)
        runs = pd.read_csv(os.path.join(out, "runs.csv"))
        assert set(runs.model) == {"baseline", "seq", "par", "lstm_only"}
        import json
        st = json.load(open(os.path.join(out, "run_settings.json")))
        assert st["corrections"]["implementation_corrections"] == list(parse_corrections("all"))
        print(f"smoke {ds}: run_fixed.py --corrections all --quick trains and evaluates all four models; OK")
    shutil.rmtree(os.path.join(REPO, "outcomes_corrected_quick"), ignore_errors=True)


if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    try:
        check_prior_mean()
        check_sparkov(tmp)
        check_ibm(tmp)
        check_guards(tmp)
        if "--smoke" in sys.argv:
            smoke(tmp)
        print("\nAll correction checks passed.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
