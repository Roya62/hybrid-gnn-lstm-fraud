"""experiments.py: runs the directed money-flow study and writes every table and figure.

    python experiments.py --data_dir <folder> --out_dir <folder>
    python experiments.py ... --quick          # 2 epochs, checks that everything runs

Each model run is saved to <out_dir>/<dataset>/preds/<run>.npz when it finishes and is
skipped next time, so after a disconnect run the same command again.

Research questions
  RQ1  Does the directed money-flow graph help, and is it the direction and the actual
       sender-receiver pairing that help?   (graph variants, incl. the shuffled control)
  RQ2  Does deeper message passing (more hops) help, and mainly on multi-hop typologies?
  RQ3  Is there multi-hop signal at all, and does the GNN learn more than flagging
       proximity to known laundering?     (exposure analysis, guilt-by-association baseline)

Outputs in <out_dir>:
  table1_datasets.csv            dataset and graph statistics
  table2_variants.csv            F1, precision, recall, PR-AUC per graph variant (RQ1)
  table3_typology_<ds>.csv       recall by typology per variant
  table4_depth.csv               depth 1-4: overall F1, hub and multi-hop recall (RQ2)
  table5_exposure_<ds>.csv       laundering rate by hop distance to known laundering (RQ3)
  table6_bootstrap_<ds>.csv      paired cluster-bootstrap F1 differences
  table7_cost.csv                parameters, training time, peak GPU memory
  fig1_exposure_<ds>.png, fig2_typology_<ds>.png, fig3_depth.png
  RESULTS.md                     all of the above in one file
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

from association import exposure_table, heuristic_scores
from config import Config
from data import build_bundle, prepare_dataset
from evaluate import evaluate_run, paired_bootstrap
from graphs import graph_statistics
from train import get_device, train_gnn, train_mlp

warnings.filterwarnings("ignore", message="Mean of empty slice")

LABEL = {"none": "No graph (MLP)", "heuristic": "Guilt by association (no learning)",
         "undirected": "Undirected flow graph", "incoming": "Incoming money only",
         "outgoing": "Outgoing money only", "directed": "Directed flow graph (in + out)",
         "shuffled": "Directed, degree-preserving shuffle"}


def md_table(df):
    try:
        return df.to_markdown(index=False, floatfmt=".3f")
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


def run_or_load(path, fn):
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True); print(f"    cached: {os.path.basename(path)}")
        return z["p_va"], z["p_te"], json.loads(str(z["info"]))
    p_va, p_te, info = fn()
    np.savez_compressed(path, p_va=p_va, p_te=p_te, info=json.dumps(info))
    return p_va, p_te, info


def run_dataset(name, cfg, depth=False):
    out = os.path.join(cfg.OUT_DIR, name); pdir = os.path.join(out, "preds"); os.makedirs(pdir, exist_ok=True)
    print(f"\n{'=' * 70}\n {name}\n{'=' * 70}")
    df, rep = prepare_dataset(name, cfg)
    B = build_bundle(df, cfg)
    del df
    y_va, y_te = B["y"][B["split"] == 1], B["y"][B["split"] == 2]
    typ_te = B["typology"][B["split"] == 2]
    sender_te = B["src"][B["split"] == 2]

    tr = B["split"] == 0
    stats = {**rep["stats"], **{f"train_graph_{k}": v for k, v in
                                graph_statistics(B["src"][tr], B["dst"][tr], B["n_nodes"]).items()}}
    for i, s in enumerate(["train", "validation", "test"]):
        stats[f"{s}_transactions"] = int((B["split"] == i).sum())
        stats[f"{s}_laundering"] = int(B["y"][B["split"] == i].sum())

    print("  exposure analysis ...")
    exposure = exposure_table(B, cfg)
    exposure.to_csv(os.path.join(cfg.OUT_DIR, f"table5_exposure_{name}.csv"), index=False)
    stats["exposure_base_rate"] = exposure.attrs["base_rate"]; stats["exposure_seed_accounts"] = exposure.attrs["seed_accounts"]

    runs, dev = {}, get_device(cfg)
    for seed in cfg.SEEDS:
        print(f"\n  --- seed {seed} ---")
        runs[("heuristic", cfg.GNN_LAYERS, seed)] = run_or_load(
            os.path.join(pdir, f"heuristic_s{seed}.npz"), lambda: (*heuristic_scores(B, cfg), {"n_params": 0}))
        runs[("none", cfg.GNN_LAYERS, seed)] = run_or_load(
            os.path.join(pdir, f"none_s{seed}.npz"), lambda s=seed: train_mlp(B, cfg, seed=s))
        graphs = None                                       # real graph, shared by all non-shuffled variants
        variants = [v for v in cfg.VARIANTS if v != "none"]
        depth_runs = [(v, L) for v in cfg.DEPTH_VARIANTS for L in cfg.DEPTHS] if depth else []
        todo = [(v, cfg.GNN_LAYERS) for v in variants] + [r for r in depth_runs if r[1] != cfg.GNN_LAYERS]
        for v, L in todo:
            path = os.path.join(pdir, f"{v}_L{L}_s{seed}.npz")
            if os.path.exists(path):
                runs[(v, L, seed)] = run_or_load(path, None); continue

            def fn(v=v, L=L, s=seed):
                nonlocal graphs
                if v == "shuffled":
                    p_va, p_te, _, info = train_gnn(B, cfg, v, L, s)
                else:
                    p_va, p_te, graphs, info = train_gnn(B, cfg, v, L, s, graphs=graphs)
                return p_va, p_te, info
            runs[(v, L, seed)] = run_or_load(path, fn)

    # ---------------- evaluation ----------------
    ev = {k: evaluate_run(r[0], r[1], y_va, y_te, typ_te, cfg) for k, r in runs.items()}
    order = ["none", "heuristic"] + [v for v in cfg.VARIANTS if v != "none"]
    rows, trows, crows = [], [], []
    for v in order:
        ms = [ev[(v, cfg.GNN_LAYERS, s)] for s in cfg.SEEDS]
        row = {"dataset": name, "variant": v, "description": LABEL[v]}
        for k in ("f1", "precision", "recall", "pr_auc"):
            vals = [m[k] for m in ms]
            row[k] = float(np.mean(vals))
            if len(vals) > 1:
                row[k + "_sd"] = float(np.std(vals, ddof=1))
        rows.append(row)
        trows.append({"variant": v, **{t: float(np.nanmean([m["typology_recall"][t] for m in ms]))
                                         for t in cfg.TYPOLOGY_ORDER + ["hub_typologies", "multi_hop_typologies"]}})
        info = runs[(v, cfg.GNN_LAYERS, cfg.SEEDS[0])][2]
        crows.append({"dataset": name, "variant": v, **{k: info.get(k) for k in ("n_params", "train_minutes", "peak_gpu_mb")}})
    t3 = pd.DataFrame(trows)
    t3.to_csv(os.path.join(cfg.OUT_DIR, f"table3_typology_{name}.csv"), index=False)
    typ_counts = {t: int(((typ_te == t) & (y_te == 1)).sum()) for t in cfg.TYPOLOGY_ORDER}

    drows = []
    if depth:
        for v in cfg.DEPTH_VARIANTS:
            for L in cfg.DEPTHS:
                ms = [ev[(v, L, s)] for s in cfg.SEEDS]
                drows.append({"variant": v, "layers": L, "f1": float(np.mean([m["f1"] for m in ms])),
                              "pr_auc": float(np.mean([m["pr_auc"] for m in ms])),
                              "hub_recall": float(np.mean([m["typology_recall"]["hub_typologies"] for m in ms])),
                              "multi_hop_recall": float(np.mean([m["typology_recall"]["multi_hop_typologies"] for m in ms]))})

    s0 = cfg.SEEDS[0]
    pairs = [(v, "none") for v in order if v != "none"] + [
        ("directed", "undirected"), ("directed", "shuffled"), ("directed", "heuristic"),
        ("directed", "incoming"), ("directed", "outgoing")]
    brows = []
    for a, b in pairs:
        if (a, cfg.GNN_LAYERS, s0) in ev and (b, cfg.GNN_LAYERS, s0) in ev:
            pt, lo, hi = paired_bootstrap(ev[(a, cfg.GNN_LAYERS, s0)]["detected"], ev[(b, cfg.GNN_LAYERS, s0)]["detected"],
                                          y_te, sender_te, cfg.N_BOOT)
            brows.append({"comparison": f"{a} − {b}", "delta_f1": pt, "ci_lo": lo, "ci_hi": hi})
    t6 = pd.DataFrame(brows)
    t6.to_csv(os.path.join(cfg.OUT_DIR, f"table6_bootstrap_{name}.csv"), index=False)
    figures(name, cfg, exposure, t3, typ_counts)
    return stats, rows, drows, exposure, t3, t6, crows, typ_counts


def figures(name, cfg, exposure, t3, typ_counts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    for direction, mk in (("downstream", "o-"), ("upstream", "s--"), ("undirected", "^:")):
        e = exposure[(exposure.direction == direction) & (exposure.hop_distance.str.isdigit())]
        ax.plot(e.hop_distance.astype(int), e.lift_over_base, mk, color="black", label=direction)
    ax.axhline(1, color="grey", lw=0.8)
    ax.set_yscale("log"); ax.set_xlabel("Hop distance to a known laundering account (training period)")
    ax.set_ylabel("Lift in test-period laundering rate"); ax.legend(frameon=False, fontsize=8)
    ax.set_title(name, fontsize=9); fig.tight_layout()
    fig.savefig(os.path.join(cfg.OUT_DIR, f"fig1_exposure_{name}.png")); plt.close(fig)

    show = [v for v in ["none", "heuristic", "undirected", "directed", "shuffled"] if v in set(t3.variant)]
    typ = [t for t in cfg.TYPOLOGY_ORDER if typ_counts.get(t, 0) > 0]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    w = 0.8 / len(show); x = np.arange(len(typ))
    greys = np.linspace(0.95, 0.15, len(show))
    for i, v in enumerate(show):
        r = t3[t3.variant == v].iloc[0]
        ax.bar(x + (i - (len(show) - 1) / 2) * w, [r[t] for t in typ], w, color=str(greys[i]), edgecolor="black",
               lw=0.6, label=LABEL[v])
    ax.set_xticks(x); ax.set_xticklabels([f"{t}\n(n={typ_counts[t]})" for t in typ], fontsize=7)
    ax.set_ylabel("Recall (test set)"); ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.set_title(name, fontsize=9); fig.tight_layout()
    fig.savefig(os.path.join(cfg.OUT_DIR, f"fig2_typology_{name}.png")); plt.close(fig)


def depth_figure(t4, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), dpi=150, sharey=True)
    for ax, col, title in ((axes[0], "hub_recall", "Hub typologies (fan-in, fan-out)"),
                           (axes[1], "multi_hop_recall", "Multi-hop typologies")):
        for v, mk in (("directed", "o-"), ("undirected", "s--")):
            d = t4[t4.variant == v]
            ax.plot(d.layers, d[col], mk, color="black", label=LABEL[v])
        ax.set_title(title, fontsize=9); ax.set_xlabel("Message-passing layers (hops)"); ax.set_xticks(cfg.DEPTHS)
    axes[0].set_ylabel("Recall (test set)"); axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(cfg.OUT_DIR, "fig3_depth.png")); plt.close(fig)


def main(cfg, depth=True):
    os.makedirs(cfg.OUT_DIR, exist_ok=True)
    t1, t2, t4, t7, md = [], [], [], [], ["# Directed money-flow graph: results\n"]
    for name in cfg.DATASETS:
        stats, rows, drows, exposure, t3, t6, crows, typ_counts = run_dataset(name, cfg, depth and name == cfg.DEPTH_DATASET)
        t1.append(stats); t2 += rows; t4 += [{"dataset": name, **r} for r in drows]; t7 += crows
        md += [f"\n## {name}\n", f"Exposure analysis (base rate {exposure.attrs['base_rate']:.4f}, "
               f"{exposure.attrs['seed_accounts']} seed accounts)\n", md_table(exposure),
               "\nRecall by typology (test counts: " + ", ".join(f"{k} {v}" for k, v in typ_counts.items()) + ")\n",
               md_table(t3), "\nPaired cluster-bootstrap F1 differences (clusters = sender accounts)\n", md_table(t6)]
    pd.DataFrame(t1).to_csv(os.path.join(cfg.OUT_DIR, "table1_datasets.csv"), index=False)
    T2 = pd.DataFrame(t2); T2.to_csv(os.path.join(cfg.OUT_DIR, "table2_variants.csv"), index=False)
    pd.DataFrame(t7).to_csv(os.path.join(cfg.OUT_DIR, "table7_cost.csv"), index=False)
    T1 = pd.DataFrame(t1).set_index("dataset").T.reset_index().rename(columns={"index": "statistic"})
    md[1:1] = ["\n## Datasets\n", md_table(T1),
               "\n## Graph variants (RQ1)\n", md_table(T2.drop(columns=["description"]))]
    if t4:
        T4 = pd.DataFrame(t4); T4.to_csv(os.path.join(cfg.OUT_DIR, "table4_depth.csv"), index=False)
        depth_figure(T4, cfg); md += ["\n## Depth (RQ2)\n", md_table(T4)]
    md += ["\n## Cost\n", md_table(pd.DataFrame(t7))]
    open(os.path.join(cfg.OUT_DIR, "RESULTS.md"), "w").write("\n".join(md) + "\n")
    print(f"\nAll results written to {cfg.OUT_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None); ap.add_argument("--out_dir", default=None)
    ap.add_argument("--datasets", default=None, help="comma list, e.g. HI-Small,LI-Small")
    ap.add_argument("--no_depth", action="store_true", help="skip the depth experiment")
    ap.add_argument("--quick", action="store_true", help="2 epochs and 100 bootstrap resamples: checks the code runs")
    a = ap.parse_args()
    cfg = Config()
    if a.data_dir: cfg.DATA_DIR = a.data_dir
    if a.out_dir: cfg.OUT_DIR = a.out_dir
    if a.datasets: cfg.DATASETS = a.datasets.split(",")
    if a.quick:
        cfg.MAX_EPOCHS = cfg.GNN_MAX_EPOCHS = 2; cfg.N_BOOT = 100; cfg.DEPTHS = [1, 2]
        cfg.OUT_DIR = cfg.OUT_DIR.rstrip("/") + "_quick"
    main(cfg, depth=not a.no_depth)
