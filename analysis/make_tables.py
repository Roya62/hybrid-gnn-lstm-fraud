"""Build the tables of the paper from the saved results (no training).

Reads the output folders written by run_fixed.py and the analysis scripts and writes
one CSV per table to paper_tables/, then prints them.

  Table 1   GATv2 baseline: published values (Amiri and Jaf 2026a) and this study
  Table 2-3 Results per dataset, with cardholder-level cluster-bootstrap F1 intervals
  Table 4   F1 difference, hybrid minus GATv2 baseline (paired cluster bootstrap)
  Table 5   Recall by fraud category (72-hour window)
  Table 6   Recall differences by fraud category (paired cardholder-level bootstrap)
  Table 7   Ablations: F1 change relative to the unablated model
  Table A1  Size and mean node degree of the held-out test graphs
  Table A2  Computational cost on the multi-relation strategy

Usage (from the repository root):  python analysis/make_tables.py
A table is skipped, with a message, if its input files do not exist yet.
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper_tables")
# result folders; `--variant corrected` switches to the runs made with --corrections (CORRECTIONS.md)
MAIN, ABL, COST = "outcomes_fixed", "outcomes_ablation", "outcomes_cost"


def use_variant(variant):
    global OUT, MAIN, ABL, COST
    if variant == "corrected":
        OUT = os.path.join(ROOT, "paper_tables_corrected")
        MAIN, ABL, COST = "outcomes_corrected", "outcomes_ablation_corrected", "outcomes_cost_corrected"
DATASETS = ["sparkov", "ibm"]
STRATS = ["multi_relation", "hybrid", "intra_group"]
SNAME = {"multi_relation": "Multi-relation", "hybrid": "Hybrid structural-similarity",
         "intra_group": "Intra-group", "none": "None (no graph)"}
MNAME = {"baseline": "GATv2 (baseline)", "seq": "Sequential LSTM→GAT",
         "par": "Parallel LSTM‖GAT", "lstm_only": "LSTM-only"}
DNAME = {"sparkov": "Sparkov", "ibm": "IBM"}
# Amiri and Jaf (2026a), multi-relation GATv2: F1, precision, recall, AUC, AP
PUBLISHED = {"sparkov": (0.908, 0.950, 0.869, 0.994, 0.977), "ibm": (0.831, 0.881, 0.786, 0.985, 0.908)}


def path(*p):
    return os.path.join(ROOT, *p)


def read(*p):
    f = path(*p)
    return pd.read_csv(f) if os.path.exists(f) else None


def pts(v):
    """Difference in percentage points, signed, with a true minus sign."""
    x = round(100 * v, 1)
    x = 0.0 if x == 0 else x
    return ("%+.1f" % x if x != 0 else "0.0").replace("-", "−")


def pt(v):
    x = round(100 * v, 1)
    return ("%.1f" % (0.0 if x == 0 else x)).replace("-", "−")


def ci(d, lo, hi):
    return "%s (%s, %s)" % (pts(d), pt(lo), pt(hi))


def save(name, df):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False)
    print("\n" + name.replace("_", " "))
    print(df.to_string(index=False))


def runs(d, root=None):
    r = read(root or MAIN, d, "runs.csv")
    if r is not None and "seed" in r:
        r = r[r.seed == 42]
    return r


def table1():
    rows = []
    for d in DATASETS:
        r = runs(d)
        if r is None:
            print(f"Table 1: {MAIN}/{d}/runs.csv missing; skipped"); return
        b = r[(r.model == "baseline") & (r.strategy == "multi_relation")].iloc[0]
        rows.append([f"{DNAME[d]} (Amiri and Jaf 2026a)", *PUBLISHED[d]])
        rows.append([f"{DNAME[d]}, this study", *[round(b[c], 3) for c in ("f1", "prec", "rec", "auc", "ap")]])
    save("Table_1", pd.DataFrame(rows, columns=["Dataset / source", "F1", "Precision", "Recall", "AUC", "AP"]))


def table2_3():
    for d, name in (("sparkov", "Table_2"), ("ibm", "Table_3")):
        r, c = runs(d), read(MAIN, d, "cluster_ci.csv")
        if r is None or c is None:
            print(f"{name}: run analysis/cluster_bootstrap.py --dataset {d} first; skipped"); continue
        rows = []
        for s in STRATS + ["none"]:
            for m in (["lstm_only"] if s == "none" else ["baseline", "seq", "par"]):
                a = r[(r.model == m) & (r.strategy == s)]; b = c[(c.model == m) & (c.strategy == s)]
                if a.empty or b.empty:
                    continue
                a, b = a.iloc[0], b.iloc[0]
                rows.append([SNAME[s], MNAME[m], "%.3f (%.3f–%.3f)" % (b.f1, b.f1_lo, b.f1_hi),
                             *[round(a[k], 3) for k in ("prec", "rec", "auc", "ap")]])
        save(name, pd.DataFrame(rows, columns=["Strategy", "Architecture", "F1 (95% CI)",
                                               "Precision", "Recall", "AUC", "AP"]))


def table4():
    cols, out = {}, None
    for d in DATASETS:
        p = read(MAIN, d, "cluster_paired.csv")
        if p is None:
            print(f"Table 4: {MAIN}/{d}/cluster_paired.csv missing; skipped"); return
        for m in ("seq", "par"):
            v = []
            for s in STRATS:
                x = p[(p.model == m) & (p.strategy == s) & (p.reference == "baseline")].iloc[0]
                v.append(ci(x.delta_f1, x.delta_lo, x.delta_hi))
            cols[f"{DNAME[d]} {'Sequential' if m == 'seq' else 'Parallel'}"] = v
    out = pd.DataFrame({"Strategy": [SNAME[s] for s in STRATS], **cols})
    save("Table_4", out)


def table5():
    rows = {}
    for d in DATASETS:
        g = read(MAIN, d, "burst_groups_72h.csv")
        if g is None:
            print(f"Table 5: run analysis/burst_stratification.py --dataset {d} first; skipped"); return
        for _, x in g[g.group.isin(["first_fraud_on_card", "in_burst", "repeat_after_gap"])].iterrows():
            if x.recall != x.recall:      # NaN: group absent
                continue
            key = (x.model, x.strategy)
            col = f"{DNAME[d]} {x.group.replace('first_fraud_on_card', 'first').replace('_', ' ')} (n = {int(x.n):,})"
            rows.setdefault(key, {})[col] = round(x.recall, 3)
    order = [(m, s) for m in ("baseline", "seq", "par") for s in STRATS] + [("lstm_only", "none")]
    df = pd.DataFrame([{"Model": MNAME[m].split(" (")[0].split(" LSTM")[0], "Strategy": SNAME[s], **rows[(m, s)]}
                       for m, s in order if (m, s) in rows])
    save("Table_5", df)


def table6():
    rows = []
    for d in DATASETS:
        p = read(MAIN, d, "burst_paired_72h_cardholder.csv")
        if p is None:
            print(f"Table 6: run burst_stratification.py --dataset {d} --cluster cardholder first; skipped"); return
        for s in STRATS:
            row = [DNAME[d], SNAME[s]]
            for other in ("baseline", "par"):
                for grp in ("first_fraud_on_card", "in_burst"):
                    x = p[(p.reference == "seq") & (p.ref_strategy == s) & (p.other == other) & (p.group == grp)].iloc[0]
                    row.append(ci(x.diff_reference_minus_other, x.diff_ci_lo_cluster, x.diff_ci_hi_cluster))
            rows.append(row)
    save("Table_6", pd.DataFrame(rows, columns=["Dataset", "Strategy", "Seq − GATv2, first fraud", "Seq − GATv2, in burst",
                                                "Seq − Par, first fraud", "Seq − Par, in burst"]))


def table7():
    spec = [("Sequential", "Shuffled history", "shuffled_history", "seq"), ("Sequential", "MLP encoder", "mlp_encoder", "seq"),
            ("Parallel", "Shuffled history", "shuffled_history", "par"), ("Parallel", "Concatenation", "concat_fusion", "par"),
            ("LSTM-only", "Shuffled history", "shuffled_history", "lstm_only")]
    rows = []
    for arch, name, abl, m in spec:
        row = [arch, name]
        for d, strats in (("sparkov", STRATS), ("ibm", STRATS)):
            v = read(ABL, abl, d, "variant_vs_main.csv")
            for s in strats:
                s2 = "none" if m == "lstm_only" else s
                x = None if v is None else v[(v.model == m) & (v.strategy == s2)]
                ok = x is not None and not x.empty and (m != "lstm_only" or s == "multi_relation")
                row.append(ci(x.iloc[0].vs_main_same_model_delta, x.iloc[0].vs_main_same_model_lo,
                              x.iloc[0].vs_main_same_model_hi) if ok else "—")
        rows.append(row)
    save("Table_7", pd.DataFrame(rows, columns=["Architecture", "Ablation", "Sparkov multi-relation", "Sparkov hybrid",
                                                "Sparkov intra-group", "IBM multi-relation", "IBM hybrid",
                                                "IBM intra-group"]))


def table_a1():
    rows = []
    for d in DATASETS:
        g = read(COST, d, "graph_stats.csv")
        if g is None:
            print(f"Table A1: {COST}/{d}/graph_stats.csv missing; skipped"); return
        for s in STRATS:
            t = g[(g.graph == "test") & (g.strategy == s)]
            und = ((t.n_edges_directed - t.n_self_loops) / 2).mean()
            rows.append([DNAME[d], SNAME[s], int(t.n_nodes.iloc[0]), int(round(und)),
                         round(t.mean_degree_excl_self_loops.mean(), 1)])
    save("Table_A1_graphs", pd.DataFrame(rows, columns=["Dataset", "Strategy", "Nodes", "Undirected edges",
                                                        "Mean node degree (no self-loops)"]))


def table_a2():
    rows = []
    for d in DATASETS:
        r = runs(d, COST)
        if r is None:
            print(f"Table A2: {COST}/{d}/runs.csv missing; skipped"); return
        for m in ("baseline", "seq", "par", "lstm_only"):
            x = r[(r.model == m) & (r.strategy.isin(["multi_relation", "none"]))].iloc[0]
            rows.append([DNAME[d], MNAME[m].split(" (")[0], int(x.n_params), round(x.train_minutes, 1),
                         round(x.infer_seconds, 1), round(x.peak_gpu_mb / 1000, 1)])
    save("Table_A2", pd.DataFrame(rows, columns=["Dataset", "Model", "Parameters", "Training time (min)",
                                                 "Inference time (s)", "Peak GPU memory (GB)"]))


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--variant", default="original", choices=["original", "corrected"])
    use_variant(_ap.parse_args().variant)
    pd.set_option("display.width", 250)
    for f in (table1, table2_3, table4, table5, table6, table7, table_a1, table_a2):
        f()
    print(f"\nCSV files written to {OUT}")
