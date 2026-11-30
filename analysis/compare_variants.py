"""Compare variant runs (ablations, IBM baseline isolation) with the main runs.

For every transaction-level prediction file in <variant-dir>/<dataset>/predictions
it reports, on the SAME held-out test set:
  - the variant's F1 with a 95% cardholder-level cluster-bootstrap CI
  - F1(variant) - F1(main run of the same model and strategy), paired cluster bootstrap
  - F1(variant) - F1(main GATv2 baseline, same strategy), paired cluster bootstrap
Clusters: Sparkov cc_num; IBM User (all cards of a user together). 2,000 resamples.

Usage:
  python analysis/compare_variants.py --dataset ibm --variant-dir outcomes_ablation/concat_fusion
  python analysis/compare_variants.py --dataset ibm --variant-dir outcomes_isolation/no_card_uid
Writes <variant-dir>/<dataset>/variant_vs_main.csv
"""
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from cluster_bootstrap import cluster_ids, per_cluster_counts, metrics, PAT  # noqa: E402


def load_pred(f, meta):
    z = np.load(f)
    order = np.argsort(z["test_index"])
    if not np.array_equal(np.sort(z["test_index"]), meta["idx"].to_numpy()):
        raise SystemExit(f"{f}: test set differs from the main runs' test set")
    y = z["y"][order].astype(int)
    if not np.array_equal(y, meta["y"].to_numpy().astype(int)):
        raise SystemExit(f"{f}: labels differ from test_meta")
    return y, (z["p"][order] >= float(z["thr"])).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ibm", "sparkov"])
    ap.add_argument("--variant-dir", required=True)
    ap.add_argument("--ref-dir", default="outcomes_fixed")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    vdir = os.path.join(ROOT, args.variant_dir, args.dataset)
    rdir = os.path.join(ROOT, args.ref_dir, args.dataset)
    rows = []
    for meta_f in sorted(glob.glob(os.path.join(rdir, "test_meta_seed*.csv.gz"))):
        seed = int(re.search(r"seed(\d+)", meta_f).group(1))
        meta = pd.read_csv(meta_f).sort_values("idx").reset_index(drop=True)
        codes, uniq = pd.factorize(cluster_ids(meta, args.dataset)); C = len(uniq)
        rng = np.random.default_rng(args.seed)
        draws = rng.integers(0, C, size=(args.n_boot, C))
        W = np.zeros((args.n_boot, C)); np.add.at(W, (np.repeat(np.arange(args.n_boot), C), draws.ravel()), 1.0)
        cnt = lambda y, pr: per_cluster_counts(y, pr, codes, C)
        boot = lambda c: metrics(W @ c[0], W @ c[1], W @ c[2])[0]
        point = lambda c: float(metrics(c[0].sum(), c[1].sum(), c[2].sum())[0])
        for f in sorted(glob.glob(os.path.join(vdir, "predictions", f"*_seed{seed}.npz"))):
            m = PAT.search(os.path.basename(f))
            if m is None:
                continue
            model, strat = m.group(1), m.group(2)
            cv = cnt(*load_pred(f, meta)); bv = boot(cv)
            lo, hi = np.percentile(bv, [2.5, 97.5])
            row = dict(seed=seed, variant=args.variant_dir, model=model, strategy=strat, n_clusters=C,
                       f1=point(cv), f1_lo=lo, f1_hi=hi)
            for tag, ref in (("vs_main_same_model", f"{model}_{strat}"),
                             ("vs_main_baseline", f"baseline_{strat if strat != 'none' else 'multi_relation'}")):
                rf = os.path.join(rdir, "predictions", f"{ref}_seed{seed}.npz")
                if not os.path.exists(rf):
                    continue
                cr = cnt(*load_pred(rf, meta)); d = bv - boot(cr)
                dlo, dhi = np.percentile(d, [2.5, 97.5])
                row.update({f"{tag}_ref": ref, f"{tag}_ref_f1": point(cr),
                            f"{tag}_delta": point(cv) - point(cr), f"{tag}_lo": dlo, f"{tag}_hi": dhi})
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(vdir, "variant_vs_main.csv"), index=False)
    pd.set_option("display.width", 220)
    print(out.round(4).to_string(index=False))
    print(f"\nSaved {os.path.join(vdir, 'variant_vs_main.csv')}")


if __name__ == "__main__":
    main()
