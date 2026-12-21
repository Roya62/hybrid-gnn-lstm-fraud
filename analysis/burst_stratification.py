"""
burst_stratification.py — test the burst-detection hypothesis directly.

Hypothesis (paper, Section 5): the Sequential LSTM->GAT model does better
because the causal LSTM recognises fraud that follows earlier fraud on the
same card (within a burst), not because it detects the first fraud better.

Prediction that would SUPPORT it:  the Sequential model's recall advantage is
concentrated in later-in-burst fraud, and small or absent for the first
fraud on a card.
Prediction that would CONTRADICT it: similar advantage in both groups, or an
advantage mainly on first frauds.

Groups (fraudulent test transactions, mutually exclusive). Card = real card
ID (Sparkov `cc_num`; IBM `User_Card`); order = time, ties broken by row order:
  first_fraud_on_card   no earlier fraud on the same card
  in_burst              an earlier fraud on the same card within --window-hours
  repeat_after_gap      an earlier fraud on the same card, but longer ago
Legitimate test transactions are split the same way (legit_after_fraud =
an earlier fraud on the same card within the window), to see whether
sequence models also raise false positives right after a burst.

Labels are used ONLY here, after prediction, to define the groups.
Fraud rows are never removed by the original downsampling and splits keep
whole cards together, so each card's fraud history is complete in the test set.

Uncertainty: Wilson 95% CI per group; for model differences, a CLUSTER
bootstrap over cards (frauds in one burst are not independent) and an exact
McNemar test within each group.

Usage (after run_fixed.py has saved predictions for the same seeds):
  python analysis/burst_stratification.py --dataset ibm --models seq,par,baseline
  python analysis/burst_stratification.py --dataset sparkov --window-hours 24
Outputs: outcomes_fixed/<dataset>/burst_groups_<W>h.csv, burst_paired_<W>h.csv, burst_equal_recall_<W>h.csv
(the last is a robustness check: every model set to the same overall recall, default 0.80;
 it uses the test set to place the threshold, so it is a diagnostic, never a headline result)
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUPS = ["first_fraud_on_card", "in_burst", "repeat_after_gap"]
LEGIT_GROUPS = ["legit_after_fraud", "legit_other"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def assign_groups(meta, window_hours):
    """meta: columns idx, card, t (seconds), y. Returns group label per row."""
    m = meta.sort_values(["card", "t", "idx"], kind="mergesort").copy()
    w = window_hours * 3600
    # time of the most recent EARLIER fraud on the same card (strictly earlier rows)
    last_fraud_t = (m["t"].where(m["y"] == 1)
                    .groupby(m["card"]).transform(lambda s: s.ffill().shift(1)))
    any_earlier = (m["y"].groupby(m["card"]).cumsum() - m["y"]) > 0
    gap = m["t"] - last_fraud_t
    g = np.where(m["y"] == 1,
                 np.where(~any_earlier, "first_fraud_on_card",
                          np.where(gap <= w, "in_burst", "repeat_after_gap")),
                 np.where(any_earlier & (gap <= w), "legit_after_fraud", "legit_other"))
    m["group"] = g
    m["fraud_rank_on_card"] = m["y"].groupby(m["card"]).cumsum().where(m["y"] == 1)
    return m.set_index("idx")


def cluster_boot_diff(det_a, det_b, cards, n_boot, seed):
    """Recall(B) - recall(A) within one group, resampling cards."""
    rng = np.random.default_rng(seed)
    uc, inv = np.unique(cards, return_inverse=True)
    sa = np.bincount(inv, weights=det_a); sb = np.bincount(inv, weights=det_b); n = np.bincount(inv)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(uc), len(uc))
        tot = n[i].sum()
        if tot:
            diffs.append((sb[i].sum() - sa[i].sum()) / tot)
    return np.percentile(diffs, [2.5, 97.5]) if diffs else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ibm", "sparkov"])
    ap.add_argument("--models", default="seq,par,baseline,lstm_only")
    ap.add_argument("--window-hours", type=float, default=72.0)
    ap.add_argument("--reference", default="seq", help="model compared against all others")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--cluster", default="card", choices=["card", "cardholder"],
                    help="bootstrap cluster: card (default, as before) or cardholder "
                         "(IBM: User, so a user's cards stay together; Sparkov: same as card). "
                         "cardholder writes burst_paired_<W>h_cardholder.csv")
    ap.add_argument("--root", default="outcomes_fixed",
                    help="results folder: outcomes_fixed (default) or outcomes_corrected")
    ap.add_argument("--equal-recall", type=float, default=0.80,
                    help="robustness check: group recall when every model is set to this overall recall")
    args = ap.parse_args()

    out_dir = os.path.join(REPO, args.root, args.dataset)   # real runs only (quick runs live in outcomes_fixed_quick)
    pred_dir = os.path.join(out_dir, "predictions")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    group_rows, paired_rows, eq_rows = [], [], []

    for meta_f in sorted(glob.glob(os.path.join(out_dir, "test_meta_seed*.csv.gz"))):
        seed = int(re.search(r"seed(\d+)", meta_f).group(1))
        meta = assign_groups(pd.read_csv(meta_f), args.window_hours)
        preds = {}
        for f in glob.glob(os.path.join(pred_dir, f"*_seed{seed}.npz")):
            mt = re.match(r"(.+?)_(multi_relation|hybrid|intra_group|none)_seed", os.path.basename(f))
            if mt is None:          # e.g. account-level predictions: not transaction-level, no burst groups
                continue
            model, strat = mt.groups()
            if model not in models:
                continue
            z = np.load(f)
            g = meta.loc[z["test_index"]]
            assert np.array_equal(g["y"].to_numpy(), z["y"]), f"label mismatch for {f}"
            preds[(model, strat)] = (g, z["p"], float(z["thr"]))
            # Robustness check (diagnostic, NOT a headline metric): set each model's threshold so its
            # overall test fraud recall equals --equal-recall, removing differences in operating point.
            y_all, p_all = z["y"], z["p"]
            thr_eq = float(np.quantile(p_all[y_all == 1], 1 - args.equal_recall))
            eq = {"seed": seed, "model": model, "strategy": strat, "target_recall": args.equal_recall,
                  "precision_at_target": float(y_all[p_all >= thr_eq].mean())}
            for grp in GROUPS:
                mask = (g["group"] == grp).to_numpy()
                k = int((p_all[mask] >= thr_eq).sum()); n = int(mask.sum())
                lo, hi = wilson(k, n)
                eq[f"{grp}_recall"], eq[f"{grp}_lo"], eq[f"{grp}_hi"], eq[f"{grp}_n"] = (k / n if n else np.nan), lo, hi, n
            eq_rows.append(eq)
            for grp in GROUPS + LEGIT_GROUPS:
                mask = (g["group"] == grp).to_numpy()
                n = int(mask.sum())
                flag = (z["p"][mask] >= float(z["thr"]))
                k = int(flag.sum())
                lo, hi = wilson(k, n)
                group_rows.append({
                    "seed": seed, "model": model, "strategy": strat, "group": grp, "n": n,
                    "n_cards": int(g["card"].to_numpy()[mask].size and pd.unique(g["card"].to_numpy()[mask]).size),
                    "flagged": k,
                    ("recall" if grp in GROUPS else "false_positive_rate"): k / n if n else np.nan,
                    "ci_lo": lo, "ci_hi": hi,
                    "mean_prob": float(z["p"][mask].mean()) if n else np.nan,
                    "median_prob": float(np.median(z["p"][mask])) if n else np.nan})

        # paired: reference model vs every other model, same strategy (LSTM-only vs each)
        for (model, strat), (g, p, thr) in preds.items():
            if model == args.reference:
                continue
            ref_keys = [(args.reference, strat)] if strat != "none" else \
                       [k for k in preds if k[0] == args.reference]
            for rk in ref_keys:
                if rk not in preds:
                    continue
                gr, pr, thr_r = preds[rk]
                for grp in GROUPS:
                    mask = (g["group"] == grp).to_numpy()
                    if mask.sum() == 0:
                        continue
                    det_o = (p[mask] >= thr).astype(float)
                    det_r = (pr[mask] >= thr_r).astype(float)
                    b = int(np.sum((det_r == 1) & (det_o == 0)))
                    c = int(np.sum((det_r == 0) & (det_o == 1)))
                    clu = g["card"].astype(str)
                    if args.cluster == "cardholder" and args.dataset == "ibm":
                        clu = clu.str.split("_").str[0]
                    lo, hi = cluster_boot_diff(det_o, det_r, clu.to_numpy()[mask], args.n_boot, seed)
                    paired_rows.append({
                        "seed": seed, "reference": args.reference, "ref_strategy": rk[1],
                        "other": model, "other_strategy": strat, "group": grp, "n": int(mask.sum()),
                        "recall_reference": det_r.mean(), "recall_other": det_o.mean(),
                        "diff_reference_minus_other": det_r.mean() - det_o.mean(),
                        "diff_ci_lo_cluster": lo, "diff_ci_hi_cluster": hi,
                        "reference_only_detected": b, "other_only_detected": c,
                        "mcnemar_p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0})

    if not group_rows:
        sys.exit(f"No predictions/test metadata found in {out_dir}. Run run_fixed.py first.")
    gdf = pd.DataFrame(group_rows)
    gdf.to_csv(os.path.join(out_dir, f"burst_groups_{args.window_hours:g}h.csv"), index=False)
    if paired_rows:
        suffix = "_cardholder" if args.cluster == "cardholder" else ""
        pd.DataFrame(paired_rows).to_csv(os.path.join(out_dir, f"burst_paired_{args.window_hours:g}h{suffix}.csv"), index=False)
    if eq_rows:
        pd.DataFrame(eq_rows).to_csv(os.path.join(out_dir, f"burst_equal_recall_{args.window_hours:g}h.csv"), index=False)
    print(f"window = {args.window_hours} h")
    print(gdf[gdf.group.isin(GROUPS)].groupby(["model", "strategy", "group"])[["n", "recall"]]
          .mean().round(3).unstack("group").to_string())
    print(f"\nSaved burst_groups_{args.window_hours:g}h.csv, burst_paired_{args.window_hours:g}h.csv, burst_equal_recall_{args.window_hours:g}h.csv to {out_dir}")


if __name__ == "__main__":
    main()
