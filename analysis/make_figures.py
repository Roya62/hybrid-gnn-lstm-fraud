"""Draw Figures 5, 6 and 7 of the paper from the saved results (no training).

  Figure 5  F1 by strategy and architecture on Sparkov, with cluster-bootstrap intervals
  Figure 6  the same for IBM
  Figure 7  F1 difference from the GATv2 baseline, both datasets (paired intervals)

Inputs: outcomes_fixed/<dataset>/cluster_ci.csv and cluster_paired.csv
        (python analysis/cluster_bootstrap.py --dataset <dataset>).
Output: paper_figures/figure_5.png, figure_6.png, figure_7.png

Usage (from the repository root):  python analysis/make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper_figures")
MAIN = "outcomes_fixed"   # `--variant corrected`: outcomes_corrected -> paper_figures_corrected
STRATS = ["multi_relation", "hybrid", "intra_group"]
LABELS = ["Multi-relation", "Hybrid\nstruct.-sim.", "Intra-group"]
STY = {"baseline": dict(fc="white", hatch=None, label="GATv2 (baseline)"),
       "seq": dict(fc="#4D4D4D", hatch=None, label="Sequential LSTM→GAT"),
       "par": dict(fc="#BFBFBF", hatch="//", label="Parallel LSTM‖GAT")}
DPI = 200


def load(d):
    base = os.path.join(ROOT, MAIN, d)
    return pd.read_csv(os.path.join(base, "cluster_ci.csv")), pd.read_csv(os.path.join(base, "cluster_paired.csv"))


def f1_figure(d, fname):
    c, _ = load(d)
    g = lambda m, s: c[(c.model == m) & (c.strategy == s)].iloc[0]
    fig = plt.figure(figsize=(7.6, 4.95), dpi=DPI)
    ax = fig.add_axes([0.09, 0.2, 0.89, 0.78])
    xs, bw = np.arange(3), 0.26
    for k, m in enumerate(["baseline", "seq", "par"]):
        v = np.array([g(m, s).f1 for s in STRATS])
        lo = np.array([g(m, s).f1_lo for s in STRATS]); hi = np.array([g(m, s).f1_hi for s in STRATS])
        x = xs + (k - 1) * bw
        ax.bar(x, v, bw, color=STY[m]["fc"], edgecolor="black", lw=1.0, hatch=STY[m]["hatch"], label=STY[m]["label"])
        ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor="black", lw=0.9, capsize=2.5)
        for xx, vv, hh in zip(x, v, hi):
            ax.text(xx, hh + 0.003, "%.3f" % vv, ha="center", va="bottom", fontsize=6.6)
    ax.axhline(g("lstm_only", "none").f1, ls="--", color="black", lw=1.0)
    ax.set_ylim(0, 1.05); ax.set_xticks(xs); ax.set_xticklabels(LABELS, fontsize=8)
    ax.set_ylabel("F1 score (held-out test set)", fontsize=8); ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="y", color="#DDDDDD", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    h, lab = ax.get_legend_handles_labels()
    h.append(Line2D([0], [0], ls="--", color="black", lw=1.0)); lab.append("LSTM-only")
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=7.2, bbox_to_anchor=(0.53, 0.0))
    fig.savefig(os.path.join(OUT, fname), dpi=DPI); plt.close(fig)


def delta_figure(fname):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.0), dpi=DPI, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.91, bottom=0.2, wspace=0.05)
    xs, bw = np.arange(3), 0.34
    for ax, (d, title) in zip(axes, (("sparkov", "Sparkov"), ("ibm", "IBM"))):
        _, p = load(d)
        for k, m in enumerate(["seq", "par"]):
            r = [p[(p.model == m) & (p.strategy == s) & (p.reference == "baseline")].iloc[0] for s in STRATS]
            v = np.array([100 * x.delta_f1 for x in r])
            lo = np.array([100 * x.delta_lo for x in r]); hi = np.array([100 * x.delta_hi for x in r])
            x = xs + (k - 0.5) * bw
            ax.bar(x, v, bw, color=STY[m]["fc"], edgecolor="black", lw=1.0, hatch=STY[m]["hatch"], label=STY[m]["label"])
            ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor="black", lw=0.9, capsize=3)
            for xx, vv, l_, h_ in zip(x, v, lo, hi):
                ax.text(xx, h_ + 0.2 if vv >= 0 else l_ - 0.2, ("%+.1f" % vv).replace("-", "−"), ha="center",
                        va="bottom" if vv >= 0 else "top", fontsize=7.5)
        ax.axhline(0, color="black", lw=1.0)
        ax.set_title(title, fontsize=9); ax.set_xticks(xs); ax.set_xticklabels(LABELS, fontsize=7.8)
        ax.set_ylim(-2.5, 10.5); ax.grid(axis="y", color="#DDDDDD", lw=0.6); ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("ΔF1 vs. GATv2 baseline (percentage points)", fontsize=8.5)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.savefig(os.path.join(OUT, fname), dpi=DPI); plt.close(fig)


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--variant", default="original", choices=["original", "corrected"])
    if _ap.parse_args().variant == "corrected":
        MAIN, OUT = "outcomes_corrected", os.path.join(ROOT, "paper_figures_corrected")
    plt.rcParams["font.family"] = "DejaVu Sans"
    os.makedirs(OUT, exist_ok=True)
    f1_figure("sparkov", "figure_5.png")
    f1_figure("ibm", "figure_6.png")
    delta_figure("figure_7.png")
    print("Saved figure_5.png, figure_6.png and figure_7.png to", OUT)
