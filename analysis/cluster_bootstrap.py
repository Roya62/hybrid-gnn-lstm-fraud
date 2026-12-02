"""Cardholder-level cluster bootstrap for the main results (Tables 2, 3 and 4 of the paper).

Uses only the saved test predictions; no retraining.

For every transaction-level model it reports F1, precision and recall at the
model's validation-selected threshold, with a 95% interval from a bootstrap
that resamples cardholders (clusters) with replacement, keeping all test
transactions of each sampled cardholder (with multiplicity).

For paired comparisons (each hybrid and the LSTM-only model against the GATv2
baseline on the same strategy) the SAME resampled cardholders are used for both
models in every iteration, and the interval is taken over the per-iteration
F1 differences.

Clustering unit:
  Sparkov: cc_num (one card per cardholder in this dataset)
  IBM:     User (all cards of a user stay in one cluster; card key is "<User>_<Card>")

Outputs (in outcomes_fixed/<dataset>/):
  cluster_ci.csv      per model: f1/precision/recall with 95% cluster-bootstrap CI
  cluster_paired.csv  per comparison: delta F1 with 95% paired cluster-bootstrap CI

Usage:
  python analysis/cluster_bootstrap.py --dataset ibm
  python analysis/cluster_bootstrap.py --dataset sparkov
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAT = re.compile(r"(.+?)_(multi_relation|hybrid|intra_group|none)_seed(\d+)\.npz$")


def cluster_ids(meta, dataset):
    card = meta["card"].astype(str)
    if dataset == "ibm":
        return card.str.split("_").str[0]
    return card


def per_cluster_counts(y, pred, codes, n_clusters):
    tp = np.bincount(codes, weights=((pred == 1) & (y == 1)).astype(float), minlength=n_clusters)
    fp = np.bincount(codes, weights=((pred == 1) & (y == 0)).astype(float), minlength=n_clusters)
    fn = np.bincount(codes, weights=((pred == 0) & (y == 1)).astype(float), minlength=n_clusters)
    return tp, fp, fn


def metrics(tp, fp, fn):
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return f1, prec, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ibm", "sparkov"])
    ap.add_argument("--outdir", default=None, help="default: outcomes_fixed/<dataset>")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = args.outdir or os.path.join(ROOT, "outcomes_fixed", args.dataset)
    pred_dir = os.path.join(out, "predictions")
    rows, prows = [], []
    for meta_f in sorted(glob.glob(os.path.join(out, "test_meta_seed*.csv.gz"))):
        seed = int(re.search(r"seed(\d+)", meta_f).group(1))
        meta = pd.read_csv(meta_f).sort_values("idx").reset_index(drop=True)
        cl = cluster_ids(meta, args.dataset)
        codes, uniq = pd.factorize(cl)
        C = len(uniq)
        rng = np.random.default_rng(args.seed)
        # multiplicity of each cluster in each bootstrap resample: (B, C)
        draws = rng.integers(0, C, size=(args.n_boot, C))
        W = np.zeros((args.n_boot, C), dtype=np.float64)
        np.add.at(W, (np.repeat(np.arange(args.n_boot), C), draws.ravel()), 1.0)

        counts = {}
        for f in sorted(glob.glob(os.path.join(pred_dir, f"*_seed{seed}.npz"))):
            m = PAT.search(os.path.basename(f))
            if m is None:            # account-level files: not transaction-level
                continue
            model, strat = m.group(1), m.group(2)
            z = np.load(f)
            idx = z["test_index"]
            if len(idx) != len(meta):
                raise SystemExit(f"{f}: {len(idx)} predictions but {len(meta)} test rows")
            order = np.argsort(idx)
            y, p = z["y"][order].astype(int), z["p"][order]
            if not np.array_equal(y, meta["y"].to_numpy().astype(int)):
                raise SystemExit(f"{f}: labels do not match test_meta")
            pred = (p >= float(z["thr"])).astype(int)
            tp, fp, fn = per_cluster_counts(y, pred, codes, C)
            counts[(model, strat)] = (tp, fp, fn)
            f1, pr, rc = metrics(tp.sum(), fp.sum(), fn.sum())
            bf1, bpr, brc = metrics(W @ tp, W @ fp, W @ fn)
            q = lambda a: np.percentile(a, [2.5, 97.5])
            rows.append(dict(seed=seed, model=model, strategy=strat, n_test=len(y), n_clusters=C,
                             f1=float(f1), f1_lo=q(bf1)[0], f1_hi=q(bf1)[1],
                             prec=float(pr), prec_lo=q(bpr)[0], prec_hi=q(bpr)[1],
                             rec=float(rc), rec_lo=q(brc)[0], rec_hi=q(brc)[1]))

        def paired(a, b):
            ta, fa, na = counts[a]; tb, fb, nb = counts[b]
            fa1 = metrics(W @ ta, W @ fa, W @ na)[0]
            fb1 = metrics(W @ tb, W @ fb, W @ nb)[0]
            d = fa1 - fb1
            point = metrics(ta.sum(), fa.sum(), na.sum())[0] - metrics(tb.sum(), fb.sum(), nb.sum())[0]
            lo, hi = np.percentile(d, [2.5, 97.5])
            return dict(seed=seed, model=a[0], strategy=a[1], reference=b[0], ref_strategy=b[1],
                        delta_f1=float(point), delta_lo=lo, delta_hi=hi,
                        share_boot_le_0=float((d <= 0).mean()), n_clusters=C)

        for strat in ["multi_relation", "hybrid", "intra_group"]:
            base = ("baseline", strat)
            if base not in counts:
                continue
            for model in ["seq", "par"]:
                if (model, strat) in counts:
                    prows.append(paired((model, strat), base))
            if ("lstm_only", "none") in counts:
                prows.append(paired(("lstm_only", "none"), base))
            if ("seq", strat) in counts and ("par", strat) in counts:
                prows.append(paired(("seq", strat), ("par", strat)))

    ci = pd.DataFrame(rows); pa = pd.DataFrame(prows)
    ci.to_csv(os.path.join(out, "cluster_ci.csv"), index=False)
    pa.to_csv(os.path.join(out, "cluster_paired.csv"), index=False)
    pd.set_option("display.width", 200)
    print(ci[["model", "strategy", "n_clusters", "f1", "f1_lo", "f1_hi"]].round(3).to_string(index=False))
    print()
    print(pa[["model", "strategy", "reference", "ref_strategy", "delta_f1", "delta_lo", "delta_hi"]].round(3).to_string(index=False))
    print(f"\nSaved cluster_ci.csv and cluster_paired.csv to {out}")


if __name__ == "__main__":
    main()
