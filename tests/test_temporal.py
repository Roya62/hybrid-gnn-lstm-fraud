"""Checks for the revised temporal protocol (temporal/, run_temporal.py).

  python tests/test_temporal.py           # unit and integration checks (CPU, about 2 minutes)
  python tests/test_temporal.py --smoke   # also runs run_temporal.py --quick end to end on both datasets

Synthetic datasets with the real column layout (tests/test_corrections.py).
What each check proves is printed when it passes.
"""
import importlib
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))
import test_corrections as TC  # noqa: E402  (synthetic data generators)

_MODS = ["config", "utils", "fixes", "gatv2_model", "lstm_gat_sequential_model",
         "lstm_gat_parallel_model", "lstm_only_model"]


def use(dataset):
    for m in _MODS:
        sys.modules.pop(m, None)
    for d in ("ibm", "sparkov"):
        for p in (os.path.join(REPO, d), os.path.join(REPO, "lstm_solo", d)):
            while p in sys.path:
                sys.path.remove(p)
    from temporal import data as D
    D.setup_dataset_paths(REPO, dataset)
    return D


def prepared(dataset, folder, min_fraud=3, **over):
    D = use(dataset)
    cfg = D.make_config(dataset, MIN_FRAUD_PER_SPLIT=min_fraud, KNN_BLOCK=50, **over)
    path = folder if dataset == "sparkov" else os.path.join(folder, "ibm.parquet")
    df = D.load_frame(dataset, path, cfg)
    split = D.chronological_split(df["t"].to_numpy(), df["y"].to_numpy(), cfg.TRAIN_FRAC, cfg.VAL_FRAC, min_fraud)
    feats = D.fit_transform(df, cfg, split.train_end)
    return D, cfg, df, split, feats


# ---------------------------------------------------------------------------
def check_split():
    from temporal.data import chronological_split
    rng = np.random.default_rng(0)
    t = np.sort(rng.integers(0, 500, 2000))            # many ties
    y = (rng.random(2000) < 0.05).astype(int)
    s = chronological_split(t, y, 0.70, 0.15, min_fraud=1)
    tr, va, te = t[s.train], t[s.val], t[s.test]
    assert tr.max() < va.min() and va.max() < te.min(), "partitions overlap in time"
    assert len(tr) + len(va) + len(te) == len(t)
    assert abs(len(tr) / len(t) - 0.70) < 0.02 and abs(len(va) / len(t) - 0.15) < 0.02
    try:
        chronological_split(t, np.zeros_like(y), 0.7, 0.15, min_fraud=1); raise AssertionError("no error")
    except ValueError as e:
        assert "too few frauds" in str(e)
    print("split: train < validation < test strictly in time (ties never cut), 70/15/15, "
          "too few frauds refused; OK")


def check_data(folder):
    # Sparkov: every transaction kept, chronological, causal history features on the full data
    D, cfg, df, split, feats = prepared("sparkov", folder)
    raw = pd.concat([pd.read_csv(os.path.join(folder, f)) for f in ("fraudTest.csv", "fraudTrain.csv")])
    assert len(df) == len(raw) and df["y"].sum() == raw["is_fraud"].sum(), "rows were deleted"
    assert np.all(np.diff(df["t"].to_numpy()) >= 0)
    for _, g in df.groupby("card"):
        prev = g["amt"].expanding().mean().shift(1).fillna(g["amt"])
        assert np.allclose(g["amt_to_avg_c"], g["amt"] / (prev + 1e-10), rtol=1e-5)
        gap = np.diff(g["t"].to_numpy()) / 60.0
        assert np.allclose(g["trans_time_diff_c"].to_numpy()[1:], gap, rtol=1e-6, atol=1e-3)
    assert "amt_to_avg_c" in feats.info["num_cols"] and "amt_to_avg" not in feats.info["num_cols"]
    print("sparkov data: no transaction deleted; chronological; history features from earlier "
          "transactions of the full data; OK")

    # preprocessing = original fold preprocessor fitted on the training period
    utils = importlib.import_module("utils")
    prep = utils.FoldPreprocessor(cfg.CATEGORICAL_COLS, cfg.NUMERICAL_COLS).fit(df.iloc[:split.train_end])
    enc = prep.transform(df)
    assert np.array_equal(enc[cfg.CATEGORICAL_COLS].to_numpy(np.int64), feats.cat)
    assert np.allclose(enc[prep.num_cols].to_numpy(np.float32), feats.num, atol=1e-4)
    # nothing after the training period affects the encoders and scalers
    df2 = df.copy(); df2.loc[split.train_end:, "amt_to_avg_c"] *= 50; df2.loc[split.train_end:, "merchant"] = "new"
    f2 = D.fit_transform(df2, cfg, split.train_end)
    assert np.array_equal(f2.num[:split.train_end], feats.num[:split.train_end])
    assert np.array_equal(f2.cat[:split.train_end], feats.cat[:split.train_end])
    print("sparkov preprocessing: equals the original fold preprocessor fitted on the training period; "
          "later data never changes it; OK")

    # IBM
    D, cfg, df, split, feats = prepared("ibm", folder)
    raw = pd.read_parquet(os.path.join(folder, "ibm.parquet"))
    assert len(df) == len(raw) and df["y"].sum() == (raw["Is Fraud?"] == "Yes").sum()
    utils = importlib.import_module("utils")
    prep = utils.FoldPreprocessor(cfg).fit(df.iloc[:split.train_end])
    Xd, Xh, Xl, _ = prep.transform(df)
    assert np.allclose(Xd, feats.dense, atol=1e-5) and np.array_equal(Xh, feats.high) and np.array_equal(Xl, feats.low)
    assert "user_avg_amount_c" in feats.info["dense_cols"]
    # user sample: whole users with complete histories; their features unchanged
    D2, cfg2, dfu, _, _ = prepared("ibm", folder, min_fraud=0, USER_FRACTION=0.5)
    kept = set(dfu["User"])
    assert 0 < len(kept) < raw["User"].nunique()
    full_k = df[df["User"].isin(kept)].sort_values(["t", "orig_row"])
    assert len(full_k) == len(dfu)
    assert np.allclose(np.sort(full_k["user_avg_amount_c"]), np.sort(dfu["user_avg_amount_c"]))
    print("ibm data: no transaction deleted; preprocessing equals the original; user sample keeps "
          "complete histories with unchanged features; OK")


def check_graphs(folder):
    from temporal.graphs import build_causal_edges, chain_edges
    for ds in ("sparkov", "ibm"):
        D, cfg, df, split, feats = prepared(ds, folder)
        n = len(df)
        for strat in ("multi_relation", "hybrid", "intra_group"):
            src, dst = build_causal_edges(strat, df, feats, cfg, verbose=False)
            assert len(src) > 0 and np.all(src < dst), f"{ds} {strat}: edge from the future"
            assert len(np.unique(src * n + dst)) == len(src)
            # in-edges of early nodes do not depend on later transactions
            cut = int(0.6 * n)
            f2 = D.Features(feats.kind, **{k: (v.copy() if isinstance(v, np.ndarray) else v)
                                           for k, v in feats.__dict__.items() if k != "kind"})
            rng = np.random.default_rng(1)
            for a in ("num", "dense"):
                arr = getattr(f2, a)
                if arr is not None:
                    arr[cut:] = rng.normal(size=arr[cut:].shape)
            s2, d2 = build_causal_edges(strat, df, f2, cfg, verbose=False)
            e1 = set(zip(src[dst < cut].tolist(), dst[dst < cut].tolist()))
            e2 = set(zip(s2[d2 < cut].tolist(), d2[d2 < cut].tolist()))
            assert e1 == e2, f"{ds} {strat}: later features changed earlier edges"
        # chain rule brute force: each node <- its k preceding nodes of the group
        g = df["merchant" if ds == "sparkov" else "Merchant Name"].to_numpy()
        s, d = chain_edges(g, 2)
        got = set(zip(s.tolist(), d.tolist())); exp = set()
        for _, idx in pd.Series(np.arange(n)).groupby(g):
            idx = idx.to_numpy()
            for i in range(len(idx)):
                exp |= {(int(idx[j]), int(idx[i])) for j in range(max(0, i - 2), i)}
        assert got == exp
    print("graphs: every edge points from an earlier to a later transaction, for all strategies and "
          "datasets; in-edges of a transaction do not change when later transactions change; "
          "relation chains equal a brute-force reference; OK")


def check_intra_and_knn():
    from temporal.graphs import intra_similarity_edges, knn_edges_causal
    rng = np.random.default_rng(3)
    n = 600; card = np.sort(rng.integers(0, 8, n)); card = rng.permutation(card)
    feat = rng.normal(size=(n, 6)).astype(np.float32)
    s, d = intra_similarity_edges(card, feat, window=20, k=3, threshold=0.2, chunk=97, device="cpu")
    fn = feat / np.linalg.norm(feat, axis=1, keepdims=True)
    exp = set()
    for c in np.unique(card):
        idx = np.flatnonzero(card == c)
        for p, i in enumerate(idx):
            prev = idx[max(0, p - 20):p]
            if len(prev) == 0:
                continue
            sims = fn[prev] @ fn[i]
            for q in np.argsort(-sims, kind="stable")[:3]:
                if sims[q] > 0.2:
                    exp.add((int(prev[q]), int(i)))
    assert set(zip(s.tolist(), d.tolist())) == exp
    s, d = knn_edges_causal(feat, k=4, block=25, verbose=False)
    assert np.all(s < d) and np.all(d >= 25)
    # recall against exact causal k-NN among earlier blocks
    hit = tot = 0
    for i in range(100, n, 37):
        earlier = np.arange((i // 25) * 25)
        exact = set(earlier[np.argsort(-(fn[earlier] @ fn[i]))[:4]].tolist())
        hit += len(exact & set(s[d == i].tolist())); tot += 4
    assert hit / tot > 0.9, hit / tot
    print("intra-group similarity edges equal a brute-force reference over the card's preceding window; "
          "causal k-NN links only to earlier blocks and recovers the exact earlier neighbours; OK")


def check_sampling():
    from temporal.train import sample_targets, monitor_set
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.02).astype(int)
    train = np.arange(3500)
    for ratio in (10, 20):
        t1 = sample_targets(train, y, ratio, np.random.default_rng(1))
        t2 = sample_targets(train, y, ratio, np.random.default_rng(2))
        pos = train[y[train] == 1]
        assert set(pos) <= set(t1) and len(set(t1)) == len(t1) and t1.max() < 3500
        assert (y[t1] == 0).sum() == ratio * len(pos)
        assert set(t1) != set(t2)                                    # re-drawn each epoch
    val = np.arange(3500, 4250)
    nodes, w = monitor_set(val, y, 0.2, rng)
    assert set(val[y[val] == 1]) <= set(nodes)
    assert abs(w.sum() - len(val)) / len(val) < 0.05                # weights restore the population
    print("sampling: every training fraud and ratio x legitimate targets, from the training period only, "
          "re-drawn each epoch; validation monitor weighted back to the natural prevalence; OK")


def check_windows_and_runner():
    import torch
    from temporal.data import card_sequences
    from temporal.batching import BatchBuilder, run_lstm_windows
    rng = np.random.default_rng(0)
    card = rng.integers(0, 5, 300)
    seq = card_sequences(card)
    b = BatchBuilder(300, torch.device("cpu"), seq=seq, window=6)
    nodes = torch.arange(300)
    win, L = b.windows(nodes)
    for i in range(300):
        exp = np.flatnonzero(card[: i + 1] == card[i])[-6:]
        assert win[i][: L[i]].tolist() == exp.tolist() and (win[i][L[i]:] == -1).all()
    # the vectorised runner equals the models' own loop over the same groups
    D = use("ibm")
    seqm = importlib.import_module("lstm_gat_sequential_model")
    lstm = torch.nn.LSTM(7, 5, batch_first=True); x = torch.randn(40, 7)
    groups = [list(range(0, 12)), [12], list(range(13, 33)), list(range(33, 40))]
    ref = seqm._run_lstm_over_groups(lstm, x, groups, torch.device("cpu"))
    W = 20
    gi = torch.full((4, W), -1, dtype=torch.long)
    for r, g in enumerate(groups):
        gi[r, :len(g)] = torch.tensor(g)
    got = run_lstm_windows(lstm, x, {"index": gi, "lengths": torch.tensor([len(g) for g in groups])}, "cpu")
    assert torch.allclose(ref, got, atol=1e-6)
    print("LSTM windows: each transaction's window is itself and its preceding transactions on the card; "
          "the vectorised runner equals the models' own LSTM loop; OK")


def check_models_exact_and_causal(folder):
    """For every model and strategy (eval mode):
    (a) a target's score is the same whatever batch it is scored in, including a single
        batch holding every node (= the full graph): the 2-hop past neighbourhood is
        complete;
    (b) changing the features of all transactions after a cut leaves every score before
        the cut unchanged: no information flows from the future."""
    import torch
    from temporal.graphs import build_causal_edges
    from temporal.batching import GraphIndex, BatchBuilder
    from temporal.models import KINDS, build_model, FeatureStore
    from temporal.train import predict
    dev = torch.device("cpu")
    for ds in ("sparkov", "ibm"):
        D, cfg, df, split, feats = prepared(ds, folder, SEQ_WINDOW=8)
        n = len(df); seq = D.card_sequences(df["card"].to_numpy())
        cut = int(0.7 * n)
        f2 = D.Features(feats.kind, **{k: (v.copy() if isinstance(v, np.ndarray) else v)
                                       for k, v in feats.__dict__.items() if k != "kind"})
        rng = np.random.default_rng(5)
        for a in ("num", "dense"):
            arr = getattr(f2, a)
            if arr is not None:
                arr[cut:] = rng.normal(size=arr[cut:].shape) * 3
        for a in ("cat", "high", "low"):
            arr = getattr(f2, a)
            if arr is not None and arr.shape[1]:
                arr[cut:] = 0
        s1, st1 = FeatureStore(feats, dev), FeatureStore(f2, dev)
        for strat in ("multi_relation", "intra_group"):
            src, dst = build_causal_edges(strat, df, feats, cfg, verbose=False)
            gi = GraphIndex(src, dst, n, dev)
            for name in ("baseline", "seq", "par", "lstm_only", "mlp"):
                if not KINDS[name][0] and strat != "multi_relation":
                    continue
                torch.manual_seed(0)
                model = build_model(name, ds, feats.info, cfg)
                if name == "par":                      # zero-initialised fusion: make the LSTM branch count
                    for p in model.fusion.parameters():
                        torch.nn.init.normal_(p, std=0.3)
                b = BatchBuilder(n, dev, graph=gi if KINDS[name][0] else None,
                                 seq=seq if KINDS[name][1] else None, window=cfg.SEQ_WINDOW)
                nodes = np.arange(n)
                cfg.EVAL_BATCH_SIZE = cfg.LSTM_EVAL_BATCH_SIZE = n
                full = predict(model, name, nodes, b, s1, cfg, dev, False)
                cfg.EVAL_BATCH_SIZE = cfg.LSTM_EVAL_BATCH_SIZE = 7
                small = predict(model, name, nodes, b, s1, cfg, dev, False)
                assert np.allclose(full, small, atol=1e-5), (ds, strat, name, np.abs(full - small).max())
                pert = predict(model, name, nodes, b, st1, cfg, dev, False)
                assert np.allclose(full[:cut], pert[:cut], atol=1e-5), (ds, strat, name, "future leak")
                assert not np.allclose(full[cut:], pert[cut:], atol=1e-3), (ds, strat, name, "perturbation inert")
    print("models (GATv2, Sequential, Parallel, LSTM-only, MLP; both datasets): mini-batch scores equal "
          "full-graph scores, and changing every later transaction leaves all earlier scores unchanged; OK")


def check_runner_guard(folder):
    r = subprocess.run([sys.executable, os.path.join(REPO, "run_temporal.py"), "--dataset", "sparkov",
                        "--data", folder, "--outdir", "outcomes_fixed"], capture_output=True, text=True, cwd=REPO)
    assert r.returncode != 0 and "contains 'temporal'" in r.stderr + r.stdout
    print("run_temporal: refuses to write anywhere but a 'temporal' results folder; OK")


def smoke(folder):
    for ds, data in (("sparkov", folder), ("ibm", os.path.join(folder, "ibm.parquet"))):
        out = f"outcomes_temporal_test_smoke"
        r = subprocess.run([sys.executable, os.path.join(REPO, "run_temporal.py"), "--dataset", ds, "--data", data,
                            "--quick", "--min-fraud", "3", "--outdir", out], capture_output=True, text=True, cwd=REPO)
        assert r.returncode == 0, r.stderr[-3000:]
        d = os.path.join(REPO, out + "_quick", ds)
        runs = pd.read_csv(os.path.join(d, "runs.csv"))
        assert len(runs) == 3 * 3 + 2 and set(runs.model) == {"baseline", "seq", "par", "lstm_only", "mlp"}
        for c in ("precision", "recall", "f1", "ap", "auc", "fpr"):
            assert runs[c].notna().all()
        meta = pd.read_csv(os.path.join(d, "test_meta_seed42.csv.gz"))
        z = np.load(os.path.join(d, "predictions", "seq_intra_group_seed42.npz"))
        assert np.array_equal(np.sort(z["test_index"]), meta["idx"].to_numpy())
        r2 = subprocess.run([sys.executable, os.path.join(REPO, "analysis", "cluster_bootstrap.py"), "--dataset", ds,
                             "--outdir", d, "--n-boot", "50"], capture_output=True, text=True, cwd=REPO)
        assert r2.returncode == 0, r2.stderr[-2000:]
        print(f"smoke {ds}: run_temporal.py --quick trains and evaluates all models and strategies; "
              "cluster_bootstrap.py reads its outputs; OK")
        shutil.rmtree(os.path.join(REPO, out + "_quick"), ignore_errors=True)


if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    try:
        TC.make_sparkov(tmp, n_cards=60); TC.make_ibm(os.path.join(tmp, "ibm.parquet"), n_users=40)
        check_split()
        check_sampling()
        check_intra_and_knn()
        check_windows_and_runner()
        check_data(tmp)
        check_graphs(tmp)
        check_models_exact_and_causal(tmp)
        check_runner_guard(tmp)
        if "--smoke" in sys.argv:
            smoke(tmp)
        print("\nAll temporal-protocol checks passed.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
