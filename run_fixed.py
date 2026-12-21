"""
run_fixed.py: train and evaluate the models reported in the paper.

For each dataset, graph strategy and model, runs the five-fold group-aware protocol,
evaluates the five-model ensemble on the held-out test set and writes
outcomes_fixed/<dataset>/runs.csv plus one prediction file per run (used by the
scripts in analysis/).

Settings that differ from the released code of Amiri and Jaf (2026a):
  - IBM cards are identified by the user-card pair (User_Card), for graph edges and
    LSTM sequences                                         [--no-card-uid to disable]
  - the IBM baseline uses GATv2Conv, like the hybrids      [--no-gatv2conv to disable]
  - early stopping in every fold; per-node attention in the Parallel fusion

Examples (from the repository root):
  python run_fixed.py --dataset ibm --data /content/drive/MyDrive/reduced_dataset.parquet --seeds 42
  python run_fixed.py --dataset sparkov --data /content/data --seeds 42   # folder with fraudTrain.csv, fraudTest.csv
  python run_fixed.py ... --models baseline,seq --strategies intra_group
  python run_fixed.py ... --resume       # after an interruption: skip runs already finished
  python run_fixed.py ... --quick        # few epochs, 2 folds: checks the code runs; results meaningless

Further options (results go to a separate folder; outcomes_fixed is never touched):
  --ablation shuffled_history|concat_fusion|mlp_encoder   (see ablations.py)
        output folder: outcomes_ablation/<ablation>/<dataset>
  --outdir NAME          output root folder instead of outcomes_fixed (e.g. outcomes_cost)
  --graph-stats          also save graph_stats.csv (nodes, edges, mean degree of every graph built)
  --models account       account-level model (account_level/, not part of the paper)
Every run also records training minutes, test-inference seconds and peak GPU memory.

Corrected implementation (see CORRECTIONS.md; not used for the results in outcomes_fixed):
  --corrections all      chrono_order + causal_features + presample_features
  --corrections chrono_order,causal_features    any subset, to attribute changes
        output folder: outcomes_corrected/<dataset> (or --outdir); never outcomes_fixed
  --corrections none     (default) the code path behind outcomes_fixed, unchanged
"""
import argparse
import importlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from analysis.stats import bootstrap_ci, paired_bootstrap_diff, mcnemar, n_params  # noqa: E402
import ablations  # noqa: E402
from corrections.common import parse_corrections  # noqa: E402

ALL_MODELS = ["baseline", "seq", "par", "lstm_only", "account"]
ALL_STRATEGIES = ["multi_relation", "hybrid", "intra_group"]
ACCOUNT_STRATEGIES = ["similarity", "shared_merchant", "combined"]
MODULES = {"baseline": "gatv2_model", "seq": "lstm_gat_sequential_model",
           "par": "lstm_gat_parallel_model", "lstm_only": "lstm_only_model",
           "account": "account_gat_homogeneous_model"}


def setup_paths(dataset):
    os.chdir(os.path.join(REPO, dataset))            # OUTCOME_DIR "../outcomes_fixed" -> repo root
    sys.path.insert(0, os.path.join(REPO, "account_level", dataset))  # account-level model (not in the paper)
    sys.path.insert(0, os.path.join(REPO, "lstm_solo", dataset))
    sys.path.insert(0, os.path.join(REPO, dataset))  # dataset folder first: its utils/config win


def make_cfg(dataset, seed, args, account=False):
    if dataset == "ibm":
        fixes = importlib.import_module("fixes")
        if account:
            acc = importlib.import_module("account_gat_homogeneous_model")
            cfg = type("AccountFixed", (acc.AccountFraudConfig,), {"OUTCOME_DIR": "../outcomes_fixed"})()
        elif args.no_card_uid:
            cfg = type("IBMOutFixed", (importlib.import_module("config").IBMFraudConfig,),
                       {"OUTCOME_DIR": "../outcomes_fixed"})()
        else:
            cfg = fixes.IBMFraudConfigFixed()
    else:
        fixes = importlib.import_module("fixes")
        if account:
            acc = importlib.import_module("account_gat_homogeneous_model")
            cfg = type("AccountFixed", (acc.CardAccountConfig,), {"OUTCOME_DIR": "../outcomes_fixed"})()
        else:
            cfg = fixes.CardFraudConfigFixed()
    cfg.SEED = seed
    if args.corrections:
        importlib.import_module(f"corrections.{dataset}").apply_to_config(cfg, args.corrections)
    if args.quick:
        cfg.MAX_EPOCHS, cfg.N_SPLITS, cfg.EVAL_EVERY, cfg.PATIENCE_CHECKS = 10, 2, 5, 1
        cfg.OUTCOME_DIR = "../outcomes_corrected_quick" if args.corrections else "../outcomes_fixed_quick"  # plots too: never mix with real runs
    return cfg


def load_data(dataset, path, args):
    utils = importlib.import_module("utils")
    if dataset == "ibm":
        fixes = importlib.import_module("fixes")
        cfg = importlib.import_module("config").IBMFraudConfig()
        if args.downsample_ratio:
            cfg.DOWNSAMPLE_RATIO = args.downsample_ratio
        if args.corrections:
            corr = importlib.import_module("corrections.ibm")
            df = corr.load_and_preprocess_corrected(path, cfg, args.corrections)
            return df if args.no_card_uid else fixes.add_card_uid(df)
        # identical output to utils.load_and_preprocess, but samples before parsing (low RAM)
        df = fixes.load_and_preprocess_lowmem(path, cfg)
        return df if args.no_card_uid else fixes.add_card_uid(df)
    cfg = importlib.import_module("config").CardFraudConfig()
    if args.downsample_nonfraud is not None:
        cfg.DOWNSAMPLE_NONFRAUD = args.downsample_nonfraud
    if args.corrections:
        corr = importlib.import_module("corrections.sparkov")
        return corr.load_and_preprocess_corrected(os.path.join(path, "fraudTrain.csv"),
                                                  os.path.join(path, "fraudTest.csv"), cfg, args.corrections)
    return utils.load_and_preprocess(train_path=os.path.join(path, "fraudTrain.csv"),
                                     test_path=os.path.join(path, "fraudTest.csv"), cfg=cfg)


def get_module(dataset, model, args):
    mod = importlib.import_module(MODULES[model])
    if dataset == "ibm":
        fixes = importlib.import_module("fixes")
        if model == "baseline":
            fixes.patch_gatv2_module(mod, use_gatv2conv=not args.no_gatv2conv, fix_early_stop=True)
        if model == "account":
            fixes.patch_account_module(mod, use_gatv2conv=not args.no_gatv2conv, fix_early_stop=True)
    return mod


def account_reference_baselines(res, cfg):
    """All-fraud prediction and logistic regression on the same account features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler
    dev, test = res["df_dev"], res["df_test"]
    y_dev, y_te = dev[cfg.TARGET_COL].to_numpy(), test[cfg.TARGET_COL].to_numpy()
    feat = getattr(cfg, "DENSE_FEATURE_COLS", None) or getattr(cfg, "NUMERICAL_COLS", [])  # IBM / Sparkov names
    cols = [c for c in feat if c in dev.columns]
    sc = StandardScaler().fit(dev[cols].fillna(0))
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(dev[cols].fillna(0)), y_dev)
    p = lr.predict_proba(sc.transform(test[cols].fillna(0)))[:, 1]
    two = len(np.unique(y_te)) == 2
    return {"prevalence": float(y_te.mean()),
            "all_fraud_f1": float(f1_score(y_te, np.ones_like(y_te))),
            "logreg_auc": float(roc_auc_score(y_te, p)) if two else np.nan,
            "logreg_ap": float(average_precision_score(y_te, p)) if two else np.nan,
            "n_test_accounts": int(len(y_te))}


def save_test_meta(dataset, df_test, cfg, out_dir, seed):
    """Card ID, time and label of each test transaction (for burst_stratification.py).
    Always uses the REAL card ID, whatever key the model was trained with."""
    f = os.path.join(out_dir, f"test_meta_seed{seed}.csv.gz")
    if os.path.exists(f):
        return
    if dataset == "ibm":
        card = df_test["User"].astype(str) + "_" + df_test["Card"].astype(str)
        t = pd.to_datetime(df_test["transaction_dt"]).astype("int64") // 10**9
    else:
        card, t = df_test["cc_num"].astype(str), df_test["unix_time"].astype("int64")
    pd.DataFrame({"idx": df_test.index.to_numpy(), "card": card.to_numpy(), "t": t.to_numpy(),
                  "y": df_test[cfg.TARGET_COL].to_numpy().astype(int)}).to_csv(f, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ibm", "sparkov"])
    ap.add_argument("--data", required=True, help="IBM file path, or Sparkov folder")
    ap.add_argument("--models", default="baseline,seq,par,lstm_only",
                    help="comma list; add \"account\" for the account-level model (not in the paper)")
    ap.add_argument("--strategies", default=",".join(ALL_STRATEGIES))
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--no-card-uid", action="store_true", help="IBM: keep the original Card key")
    ap.add_argument("--no-gatv2conv", action="store_true", help="IBM: keep GATConv in the baseline")
    ap.add_argument("--quick", action="store_true", help="smoke test only")
    ap.add_argument("--resume", action="store_true",
                    help="skip model/strategy/seed runs already saved in outcomes_fixed (after a crash)")
    ap.add_argument("--ablation", default="none", choices=list(ablations.ABLATIONS))
    ap.add_argument("--outdir", default=None, help="output root folder (default outcomes_fixed)")
    ap.add_argument("--graph-stats", action="store_true", help="save graph_stats.csv")
    ap.add_argument("--corrections", default="none",
                    help="none (default) | all | comma list of chrono_order, causal_features, "
                         "presample_features; see CORRECTIONS.md")
    ap.add_argument("--downsample-ratio", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--downsample-nonfraud", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    args.corrections = parse_corrections(args.corrections)
    if args.corrections and "account" in args.models.split(","):
        raise SystemExit("--corrections applies to the transaction-level models only (not 'account')")

    data_path = os.path.abspath(args.data)
    setup_paths(args.dataset)
    # quick smoke tests go to a separate folder so they can never mix with real results
    if args.quick:
        out_root = "outcomes_corrected_quick" if args.corrections else "outcomes_fixed_quick"
    elif args.outdir:
        out_root = args.outdir
    elif args.ablation != "none":
        out_root = os.path.join("outcomes_ablation" + ("_corrected" if args.corrections else ""), args.ablation)
    elif args.corrections:
        out_root = "outcomes_corrected"
    else:
        out_root = "outcomes_fixed"
    if (args.no_card_uid or args.no_gatv2conv or args.ablation != "none" or args.corrections) \
            and out_root == "outcomes_fixed":
        raise SystemExit("variant runs must not write into outcomes_fixed: pass --outdir")
    if args.corrections and "corrected" not in out_root:
        # keeps corrected results out of every folder that holds original results
        raise SystemExit("corrected runs must write to a folder whose name contains 'corrected' "
                         "(e.g. --outdir outcomes_cost_corrected)")
    out_dir = os.path.join(REPO, out_root, args.dataset)
    pred_dir = os.path.join(out_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]

    df = load_data(args.dataset, data_path, args)
    rows, acct_rows, done = [], [], set()
    runs_csv = os.path.join(out_dir, "runs.csv")
    acct_csv = os.path.join(out_dir, "account_reference_baselines.csv")
    # Always keep results from earlier calls (other models / seeds), so a later call such as
    # `--models account` never wipes the transaction-level rows. A row is replaced only when the
    # same model/strategy/seed is run again. --resume additionally SKIPS runs already finished.
    prev_rows = pd.read_csv(runs_csv).to_dict("records") if os.path.exists(runs_csv) else []
    prev_acct = pd.read_csv(acct_csv).to_dict("records") if os.path.exists(acct_csv) else []
    key = lambda r: (r["model"], str(r["strategy"]), int(r["seed"]))
    have_pred = lambda r: os.path.exists(os.path.join(pred_dir, f"{r['model']}_{r['strategy']}_seed{int(r['seed'])}.npz"))
    rows = [r for r in prev_rows if have_pred(r)]
    acct_rows = list(prev_acct)
    if args.resume:
        done = {key(r) for r in rows}
        print(f"Resuming: {len(done)} run(s) already finished will be skipped: {sorted(done)}")
    import torch
    utils_mod = importlib.import_module("utils")
    meter = ablations.Meter()
    graph_rows = []
    gs_csv = os.path.join(out_dir, "graph_stats.csv")
    if args.graph_stats and os.path.exists(gs_csv):
        graph_rows = pd.read_csv(gs_csv).to_dict("records")
    for seed in seeds:
        for model in models:
            mod = get_module(args.dataset, model, args)
            ablations.apply_ablation(mod, model, args.ablation, seed=seed)
            meter.wrap_inference(mod)
            if args.graph_stats:
                meter.wrap_graphs(mod, utils_mod)
            if model == "account":
                cfg = make_cfg(args.dataset, seed, args, account=True)
                df_acc = mod.build_account_dataframe(df, cfg)
                runs = [(s, lambda s=s: mod.run_pipeline(df_acc, cfg, s)) for s in ACCOUNT_STRATEGIES]
            elif model == "lstm_only":
                cfg = make_cfg(args.dataset, seed, args)
                runs = [("none", lambda: mod.run_pipeline(df, cfg))]
            else:
                cfg = make_cfg(args.dataset, seed, args)
                runs = [(s, lambda s=s: mod.run_pipeline(df, cfg, s)) for s in strategies]
            if out_root != "outcomes_fixed" and not args.quick:
                cfg.OUTCOME_DIR = os.path.join(REPO, out_root)   # plots go with this run's results
            for strat, fn in runs:
                if (model, strat, seed) in done:
                    print(f"  skip (already done): {model} | {strat} | seed {seed}")
                    continue
                meter.infer_seconds, meter.graphs = 0.0, []
                if torch.cuda.is_available():
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                res = fn()
                total_s = time.time() - t0
                peak_mb = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else float("nan")
                y, p, thr = np.asarray(res["y_test"]), np.asarray(res["p_test_ens"]), float(res["thr_global"])
                net = res["all_out"][0]["model"]
                lstm_w = getattr(getattr(net, "fusion", None), "last_lstm_weight", None)
                np.savez_compressed(os.path.join(pred_dir, f"{model}_{strat}_seed{seed}.npz"),
                                    y=y, p=p, thr=thr, test_index=res["df_test"].index.to_numpy())
                ci = bootstrap_ci(y, p, thr, n_boot=args.n_boot, seed=seed)
                row = {"dataset": args.dataset, "model": model, "strategy": strat, "seed": seed,
                       "n_test": len(y), "n_test_fraud": int(y.sum()), "threshold": thr,
                       "n_params": n_params(net), "minutes": round(total_s / 60, 1),
                       "train_minutes": round((total_s - meter.infer_seconds) / 60, 2),
                       "infer_seconds": round(meter.infer_seconds, 2), "peak_gpu_mb": round(peak_mb, 1),
                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                       "ablation": args.ablation, "fusion_lstm_weight": lstm_w}
                if args.graph_stats:
                    n_te = len(res["df_test"])
                    graph_rows = [g for g in graph_rows if (g["model"], str(g["strategy"]), int(g["seed"])) != (model, strat, seed)]
                    for i, g in enumerate(meter.graphs):
                        graph_rows.append({"model": model, "seed": seed, "call": i,
                                           "graph": "test" if g["n_nodes"] == n_te else "train/val", **g})
                    pd.DataFrame(graph_rows).to_csv(gs_csv, index=False)
                for k, (v, lo, hi) in ci.items():
                    row[k], row[f"{k}_lo"], row[f"{k}_hi"] = v, lo, hi
                rows = [r for r in rows if key(r) != (model, strat, seed)] + [row]
                if model != "account":
                    save_test_meta(args.dataset, res["df_test"], cfg, out_dir, seed)
                if model == "account":
                    acct_rows = [r for r in acct_rows if (str(r["strategy"]), int(r["seed"])) != (strat, seed)]
                    acct_rows.append({"seed": seed, "strategy": strat, **account_reference_baselines(res, cfg)})
                pd.DataFrame(rows).to_csv(os.path.join(out_dir, "runs.csv"), index=False)

    runs = pd.DataFrame(rows)
    metrics = ["f1", "prec", "rec", "fnr", "auc", "ap"]
    summary = runs.groupby(["model", "strategy"])[metrics + ["n_params"]].agg(["mean", "std", "count"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(os.path.join(out_dir, "summary_mean_sd.csv"), index=False)
    if acct_rows:
        pd.DataFrame(acct_rows).to_csv(os.path.join(out_dir, "account_reference_baselines.csv"), index=False)

    # paired comparisons: every non-baseline transaction-level model vs baseline, same seed & strategy
    comps = []
    # every finished run (incl. earlier calls), not only this call's --models / --strategies
    all_models = sorted(set(runs["model"]))
    all_strats = [x for x in ALL_STRATEGIES if x in set(runs["strategy"].astype(str))]
    for seed in sorted(set(int(x) for x in runs["seed"])):
        for model in [m for m in all_models if m not in ("baseline", "account")]:
            for strat in (["none"] if model == "lstm_only" else all_strats):
                base_strats = all_strats if model == "lstm_only" else [strat]
                for bs in base_strats:
                    fa = os.path.join(pred_dir, f"baseline_{bs}_seed{seed}.npz")
                    fb = os.path.join(pred_dir, f"{model}_{strat}_seed{seed}.npz")
                    if not (os.path.exists(fa) and os.path.exists(fb)):
                        continue
                    a, b = np.load(fa), np.load(fb)
                    assert np.array_equal(a["test_index"], b["test_index"]), "test sets differ"
                    d = paired_bootstrap_diff(a["y"], a["p"], float(a["thr"]), b["p"], float(b["thr"]),
                                              n_boot=args.n_boot, seed=seed)
                    mc = mcnemar(a["y"], (a["p"] >= a["thr"]).astype(int), (b["p"] >= b["thr"]).astype(int))
                    row = {"seed": seed, "model": model, "strategy": strat, "baseline_strategy": bs, **mc}
                    for k, (v, lo, hi) in d.items():
                        row[f"delta_{k}"], row[f"delta_{k}_lo"], row[f"delta_{k}_hi"] = v, lo, hi
                    comps.append(row)
    if comps:
        pd.DataFrame(comps).to_csv(os.path.join(out_dir, "paired_vs_baseline.csv"), index=False)
    json.dump({"args": vars(args), "output_root": out_root, "corrections": {
        "card_uid": args.dataset == "ibm" and not args.no_card_uid,
        "gatv2conv_baseline": args.dataset == "ibm" and not args.no_gatv2conv,
        "early_stop_fixed": True, "fusion_fixed": True,
        "implementation_corrections": list(args.corrections)}},
        open(os.path.join(out_dir, "run_settings.json"), "w"), indent=2)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
