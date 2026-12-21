"""
rebuild_runs.py — rebuild runs.csv, summary_mean_sd.csv and paired_vs_baseline.csv for a
dataset from the saved per-transaction predictions (predictions/*.npz).

Use it if runs.csv was overwritten (e.g. by an earlier version of run_fixed.py when only
`--models account` was run). Metrics and bootstrap CIs are recomputed exactly as run_fixed.py
does; n_params / fusion_lstm_weight / minutes are kept from the existing runs.csv where present
(they cannot be recovered from predictions alone).

    python analysis/rebuild_runs.py --dataset ibm
    python analysis/rebuild_runs.py --dataset sparkov
"""
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from analysis.stats import bootstrap_ci, paired_bootstrap_diff, mcnemar  # noqa: E402

STRATS = ["multi_relation", "hybrid", "intra_group"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ibm", "sparkov"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--root", default="outcomes_fixed", help="results folder (outcomes_corrected for corrected runs)")
    args = ap.parse_args()
    out = os.path.join(REPO, args.root, args.dataset)
    pred = os.path.join(out, "predictions")
    runs_csv = os.path.join(out, "runs.csv")
    old = pd.read_csv(runs_csv) if os.path.exists(runs_csv) else pd.DataFrame()
    keep = {}
    for r in old.to_dict("records"):
        keep[(r["model"], str(r["strategy"]), int(r["seed"]))] = r

    rows = []
    for f in sorted(glob.glob(os.path.join(pred, "*_seed*.npz"))):
        m = re.match(r"(.+?)_(multi_relation|hybrid|intra_group|none|similarity|shared_merchant|combined)_seed(\d+)\.npz",
                     os.path.basename(f))
        if not m:
            continue
        model, strat, seed = m.group(1), m.group(2), int(m.group(3))
        z = np.load(f)
        y, p, thr = z["y"], z["p"], float(z["thr"])
        prev = keep.get((model, strat, seed), {})
        row = {"dataset": args.dataset, "model": model, "strategy": strat, "seed": seed,
               "n_test": len(y), "n_test_fraud": int(y.sum()), "threshold": thr,
               "n_params": prev.get("n_params", np.nan), "minutes": prev.get("minutes", np.nan),
               "fusion_lstm_weight": prev.get("fusion_lstm_weight", np.nan)}
        for k, (v, lo, hi) in bootstrap_ci(y, p, thr, n_boot=args.n_boot, seed=seed).items():
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = v, lo, hi
        rows.append(row)
        print(f"{model:10s} {strat:16s} seed {seed}: F1 {row['f1']:.3f}")
    runs = pd.DataFrame(rows)
    runs.to_csv(runs_csv, index=False)

    metrics = ["f1", "prec", "rec", "fnr", "auc", "ap"]
    summ = runs.groupby(["model", "strategy"])[metrics].agg(["mean", "std", "count"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.reset_index().to_csv(os.path.join(out, "summary_mean_sd.csv"), index=False)

    comps = []
    for seed in sorted(set(runs["seed"])):
        for model in sorted(set(runs["model"]) - {"baseline", "account"}):
            for strat in (["none"] if model == "lstm_only" else STRATS):
                for bs in (STRATS if model == "lstm_only" else [strat]):
                    fa = os.path.join(pred, f"baseline_{bs}_seed{seed}.npz")
                    fb = os.path.join(pred, f"{model}_{strat}_seed{seed}.npz")
                    if not (os.path.exists(fa) and os.path.exists(fb)):
                        continue
                    a, b = np.load(fa), np.load(fb)
                    assert np.array_equal(a["test_index"], b["test_index"]), "test sets differ"
                    d = paired_bootstrap_diff(a["y"], a["p"], float(a["thr"]), b["p"], float(b["thr"]),
                                              n_boot=args.n_boot, seed=seed)
                    mc = mcnemar(a["y"], (a["p"] >= a["thr"]).astype(int), (b["p"] >= b["thr"]).astype(int))
                    r = {"seed": seed, "model": model, "strategy": strat, "baseline_strategy": bs, **mc}
                    for k, (v, lo, hi) in d.items():
                        r[f"delta_{k}"], r[f"delta_{k}_lo"], r[f"delta_{k}_hi"] = v, lo, hi
                    comps.append(r)
    if comps:
        pd.DataFrame(comps).to_csv(os.path.join(out, "paired_vs_baseline.csv"), index=False)
    print(f"\nRebuilt runs.csv ({len(runs)} rows), summary_mean_sd.csv, paired_vs_baseline.csv in {out}")


if __name__ == "__main__":
    main()
