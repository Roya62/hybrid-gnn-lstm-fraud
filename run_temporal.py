"""
run_temporal.py: the revised (temporal) protocol for the LSTM–GAT study.

Not the protocol of the submitted results (run_fixed.py) or of Amiri and Jaf
(2026a); see TEMPORAL_PROTOCOL.md. In short:
  * every transaction is kept (no deletion); history features computed causally on the full data;
  * chronological 70/15/15 split: train < validation < test in time;
  * training targets sampled from the training period (all frauds, 1:10 or 1:20 legitimate);
  * causal graphs (edges from earlier to later transactions) on all transactions;
  * LSTM histories from the card's preceding transactions, targets or not;
  * mini-batches over the 2-hop past neighbourhood of the targets;
  * threshold chosen on the full validation set; test at the natural fraud prevalence.

Examples (repository root):
  python run_temporal.py --dataset sparkov --data /path/to/sparkov_folder --estimate
  python run_temporal.py --dataset sparkov --data /path/to/sparkov_folder --ratio 10 --seeds 42
  python run_temporal.py --dataset ibm --data /path/to/full_ibm.parquet --ratio 10 --seeds 42
  python run_temporal.py ... --models baseline,seq --strategies intra_group --resume
  python run_temporal.py ... --quick       # 2 short epochs: checks the code runs; results meaningless

Output: outcomes_temporal_r<ratio>/<dataset>/ (or --outdir, whose name must contain 'temporal'):
  runs.csv, predictions/<model>_<strategy>_seed<seed>.npz, test_meta_seed<seed>.csv.gz,
  history/<model>_<strategy>_seed<seed>.csv, split_summary.csv, graph_stats.csv,
  graphs/<strategy>.npz (cached edges), run_settings.json, estimate.csv (--estimate)
The prediction and test_meta files have the format of outcomes_fixed, so
analysis/cluster_bootstrap.py and analysis/burst_stratification.py work on them.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

ALL_MODELS = ["baseline", "seq", "par", "lstm_only", "mlp"]
ALL_STRATEGIES = ["multi_relation", "hybrid", "intra_group"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["ibm", "sparkov"])
    ap.add_argument("--data", required=True, help="IBM parquet/CSV file (all transactions), or Sparkov folder")
    ap.add_argument("--models", default=",".join(ALL_MODELS))
    ap.add_argument("--strategies", default=",".join(ALL_STRATEGIES))
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--ratio", type=int, default=10, help="legitimate training targets per fraud (10 or 20)")
    ap.add_argument("--class-weight", default="none", choices=["none", "sqrt", "balanced"])
    ap.add_argument("--seq-window", type=int, default=None, help="LSTM history length (default 32)")
    ap.add_argument("--train-frac", type=float, default=None)
    ap.add_argument("--val-frac", type=float, default=None)
    ap.add_argument("--min-fraud", type=int, default=None, help="minimum frauds per partition (default 100)")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lstm-batch-size", type=int, default=None)
    ap.add_argument("--monitor-legit-fraction", type=float, default=None)
    ap.add_argument("--fixed-targets", action="store_true", help="draw the legitimate targets once, not every epoch")
    ap.add_argument("--user-fraction", type=float, default=None,
                    help="IBM: keep this share of users with complete histories (default 1.0 = all)")
    ap.add_argument("--exclude-features", default=None,
                    help="comma list of input columns to leave out, or 'none' (default: IBM 'Year', Sparkov none)")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--estimate", action="store_true", help="time a few steps per model and extrapolate; no training")
    ap.add_argument("--estimate-steps", type=int, default=10)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default=None)
    return ap.parse_args(argv)


def out_root_for(args):
    if args.outdir:
        root = args.outdir
    else:
        root = f"outcomes_temporal_r{args.ratio}"
        if args.class_weight != "none":
            root += f"_cw{args.class_weight}"
        if args.seq_window:
            root += f"_w{args.seq_window}"
        if args.user_fraction and args.user_fraction < 1:
            root += f"_users{args.user_fraction:g}"
        if args.exclude_features is not None:
            root += "_excl-" + (args.exclude_features.replace(",", "-").replace(" ", "") or "none")
    if args.quick:
        root += "_quick"
    if "temporal" not in os.path.basename(root.rstrip("/")):
        raise SystemExit("revised-protocol runs must write to a folder whose name contains 'temporal'")
    return root


def main(argv=None):
    args = parse_args(argv)
    from temporal import data as D
    D.setup_dataset_paths(REPO, args.dataset)
    import torch
    from temporal.graphs import build_causal_edges, graph_stats
    from temporal.batching import GraphIndex, BatchBuilder
    from temporal.models import KINDS, build_model, FeatureStore
    from temporal.train import train_model, predict, max_f1_threshold, metrics_at, batch_sizes, monitor_set
    from analysis.stats import n_params

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    bad = [m for m in models if m not in ALL_MODELS] + [s for s in strategies if s not in ALL_STRATEGIES]
    if bad:
        raise SystemExit(f"unknown model/strategy: {bad}")
    out_dir = os.path.join(REPO, out_root_for(args), args.dataset)
    os.makedirs(os.path.join(out_dir, "predictions"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "history"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "graphs"), exist_ok=True)

    overrides = dict(TARGET_RATIO=args.ratio, CLASS_WEIGHT=args.class_weight, SEQ_WINDOW=args.seq_window,
                     TRAIN_FRAC=args.train_frac, VAL_FRAC=args.val_frac, MIN_FRAUD_PER_SPLIT=args.min_fraud,
                     T_MAX_EPOCHS=args.max_epochs, T_PATIENCE=args.patience, BATCH_SIZE=args.batch_size,
                     LSTM_BATCH_SIZE=args.lstm_batch_size, MONITOR_LEGIT_FRACTION=args.monitor_legit_fraction,
                     USER_FRACTION=args.user_fraction,
                     EXCLUDE_FEATURES=None if args.exclude_features is None else
                     tuple(c.strip() for c in args.exclude_features.split(",") if c.strip() and c.strip() != "none"),
                     RESAMPLE_EACH_EPOCH=False if args.fixed_targets else None)
    cfg = D.make_config(args.dataset, seed=42, **overrides)   # data and split do not depend on the model seed
    if args.quick:
        cfg.T_MAX_EPOCHS, cfg.T_PATIENCE = 2, 1
        cfg.MIN_FRAUD_PER_SPLIT = min(cfg.MIN_FRAUD_PER_SPLIT, 5)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # ---- data, split, preprocessing ----
    t0 = time.time()
    df = D.load_frame(args.dataset, os.path.abspath(args.data), cfg)
    split = D.chronological_split(df["t"].to_numpy(), df["y"].to_numpy(), cfg.TRAIN_FRAC, cfg.VAL_FRAC,
                                  cfg.MIN_FRAUD_PER_SPLIT)
    split.summary.to_csv(os.path.join(out_dir, "split_summary.csv"), index=False)
    print(split.summary.to_string(index=False))
    feats = D.fit_transform(df, cfg, split.train_end)
    seq = D.card_sequences(df["card"].to_numpy())
    y = df["y"].to_numpy().astype(np.int64)
    card_str = (df["User"].astype(str) + "_" + df["Card"].astype(str)) if args.dataset == "ibm" \
        else df["cc_num"].astype(np.int64).astype(str)
    meta = pd.DataFrame({"idx": split.test, "card": card_str.to_numpy()[split.test],
                         "t": df["t"].to_numpy()[split.test], "y": y[split.test]})
    print(f"Data ready: {len(df):,} transactions, {time.time() - t0:.0f}s")
    store = FeatureStore(feats, device)
    need_graph = any(KINDS[m][0] for m in models)

    graphs, gstats = {}, []
    for strat in (strategies if need_graph else []):
        f = os.path.join(out_dir, "graphs", f"{strat}.npz")
        if os.path.exists(f) and np.load(f)["n"] == len(df) and not args.quick:
            z = np.load(f); src, dst = z["src"], z["dst"]
            print(f"  [{strat}] edges loaded from {f}")
        else:
            tg = time.time()
            limit = 20 if (args.estimate and strat == "hybrid") else None
            src, dst = build_causal_edges(strat, df, feats, cfg, knn_max_blocks=limit)
            secs = time.time() - tg
            if limit is not None:
                n_blocks = math.ceil(len(df) / cfg.KNN_BLOCK)
                print(f"  [hybrid] k-NN timed on the first {limit} of {n_blocks} blocks; "
                      f"full build estimated at >= {secs * n_blocks / limit / 60:.0f} min (search cost grows with the index)")
                gstats.append({"strategy": strat, "nodes": "estimate", "build_seconds_estimate": secs * n_blocks / limit})
            else:
                np.savez_compressed(f, src=src, dst=dst, n=len(df))
                gstats.append({"strategy": strat, "nodes": "build", "build_seconds": secs})
        gstats += graph_stats(strat, src, dst, len(df), split)
        graphs[strat] = GraphIndex(src, dst, len(df), device)
    if gstats:
        pd.DataFrame(gstats).to_csv(os.path.join(out_dir, "graph_stats.csv"), index=False)

    runs_csv = os.path.join(out_dir, "runs.csv")
    rows = pd.read_csv(runs_csv).to_dict("records") if os.path.exists(runs_csv) else []
    done = {(r["model"], str(r["strategy"]), int(r["seed"])) for r in rows}
    est_rows = []
    settings = {k: getattr(cfg, k) for k in dir(cfg) if k.isupper()}
    json.dump({"args": vars(args), "config": settings, "n_transactions": len(df),
               "split": split.summary.astype(str).to_dict("records")},
              open(os.path.join(out_dir, "run_settings.json"), "w"), indent=2, default=str)

    for seed in seeds:
        cfg.SEED = seed
        meta.to_csv(os.path.join(out_dir, f"test_meta_seed{seed}.csv.gz"), index=False)
        for name in models:
            use_graph, use_lstm = KINDS[name]
            for strat in (strategies if use_graph else ["none"]):
                if args.resume and (name, strat, seed) in done and not args.estimate:
                    print(f"  skip (done): {name} | {strat} | seed {seed}"); continue
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                builder = BatchBuilder(len(df), device, graph=graphs.get(strat) if use_graph else None,
                                       seq=seq if use_lstm else None, window=cfg.SEQ_WINDOW)
                model = build_model(name, args.dataset, feats.info, cfg).to(device)
                rng = np.random.default_rng(seed)
                print(f"\n=== {args.dataset} | {name} | {strat} | seed {seed} | 1:{cfg.TARGET_RATIO} ===")
                if args.estimate:
                    est_rows.append(estimate(model, name, strat, y, split, builder, store, cfg, device, rng,
                                             args.estimate_steps))
                    continue
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                ts = time.time()
                model, hist, best_epoch, use_amp = train_model(
                    model, name, y, split, builder, store, cfg, device, rng,
                    max_steps_per_epoch=5 if args.quick else None)
                train_min = (time.time() - ts) / 60
                ti = time.time()
                p_val = predict(model, name, split.val, builder, store, cfg, device, use_amp)
                thr = max_f1_threshold(y[split.val], p_val)
                p_test = predict(model, name, split.test, builder, store, cfg, device, use_amp)
                infer_s = time.time() - ti
                m_val, m_test = metrics_at(y[split.val], p_val, thr), metrics_at(y[split.test], p_test, thr)
                tag = f"{name}_{strat}_seed{seed}"
                np.savez_compressed(os.path.join(out_dir, "predictions", f"{tag}.npz"),
                                    y=y[split.test], p=p_test, thr=thr, test_index=split.test,
                                    y_val=y[split.val], p_val=p_val)
                pd.DataFrame(hist).to_csv(os.path.join(out_dir, "history", f"{tag}.csv"), index=False)
                row = {"dataset": args.dataset, "model": name, "strategy": strat, "seed": seed,
                       "ratio": cfg.TARGET_RATIO, "class_weight": cfg.CLASS_WEIGHT,
                       "seq_window": cfg.SEQ_WINDOW if use_lstm else None, "threshold": thr,
                       **{k: v for k, v in m_test.items()},
                       **{f"val_{k}": v for k, v in m_val.items() if k in ("precision", "recall", "f1", "ap", "auc", "fpr")},
                       "n_test": len(split.test), "n_test_fraud": int(y[split.test].sum()),
                       "best_epoch": best_epoch, "epochs_run": len(hist), "n_params": n_params(model),
                       "train_minutes": round(train_min, 2), "infer_seconds": round(infer_s, 1),
                       "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else None,
                       "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
                print(f"  test: F1 {m_test['f1']:.4f}  P {m_test['precision']:.4f}  R {m_test['recall']:.4f}  "
                      f"AP {m_test['ap']:.4f}  AUC {m_test['auc']:.4f}  FPR {m_test['fpr']:.5f}  (thr {thr:.4f})")
                rows = [r for r in rows if (r["model"], str(r["strategy"]), int(r["seed"])) != (name, strat, seed)] + [row]
                pd.DataFrame(rows).to_csv(runs_csv, index=False)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    if args.estimate:
        est = pd.DataFrame(est_rows)
        est.to_csv(os.path.join(out_dir, "estimate.csv"), index=False)
        pd.set_option("display.width", 250)
        print("\n" + est.to_string(index=False))
    print(f"\nSaved to {out_dir}")


def estimate(model, name, strat, y, split, builder, store, cfg, device, rng, steps):
    """Time `steps` training steps and evaluation batches; extrapolate to one run."""
    import torch
    import torch.nn as nn
    from temporal.models import KINDS
    from temporal.train import sample_targets, batch_sizes, monitor_set, predict
    use_graph, use_lstm = KINDS[name]
    bs, ebs = batch_sizes(name, cfg)
    use_amp = bool(getattr(cfg, "USE_AMP", False)) and device.type == "cuda"
    targets = sample_targets(split.train, y, cfg.TARGET_RATIO, rng)
    mon_nodes, _ = monitor_set(split.val, y, cfg.MONITOR_LEGIT_FRACTION, np.random.default_rng(0))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.LR)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.BCEWithLogitsLoss()
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device)
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    times = []
    for s in range(steps + 1):                       # the first step (warm-up) is not timed
        tb = targets[s * bs:(s + 1) * bs]
        t0 = time.time()
        rows, ei, groups, trow = builder.build(tb, use_graph, use_lstm)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = crit(store.forward(model, name, rows, ei, groups)[trow].float(),
                        y_t[torch.as_tensor(tb, device=device)])
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if device.type == "cuda": torch.cuda.synchronize()
        if s: times.append(time.time() - t0)
    step_s = float(np.mean(times))
    sample = split.val[:ebs * max(1, steps // 2)]
    t0 = time.time()
    predict(model, name, sample, builder, store, cfg, device, use_amp)
    if device.type == "cuda": torch.cuda.synchronize()
    per_node = (time.time() - t0) / max(1, len(sample))
    epoch_min = (math.ceil(len(targets) / bs) * step_s + len(mon_nodes) * per_node) / 60
    full_eval_min = (len(split.val) + len(split.test)) * per_node / 60
    row = {"model": name, "strategy": strat, "train_targets_per_epoch": len(targets), "batch_size": bs,
           "seconds_per_step": round(step_s, 3), "minutes_per_epoch": round(epoch_min, 1),
           "minutes_final_val_test_scoring": round(full_eval_min, 1),
           "minutes_run_15_epochs": round(15 * epoch_min + full_eval_min, 0),
           "minutes_run_max_epochs": round(cfg.T_MAX_EPOCHS * epoch_min + full_eval_min, 0),
           "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None}
    print("  estimate:", row)
    return row


if __name__ == "__main__":
    main()
