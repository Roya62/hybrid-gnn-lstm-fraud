# Fixed Topology, Variable Architecture

Code for the paper

> **Fixed Topology, Variable Architecture: A controlled study of sequential and parallel LSTM–GAT hybrids for credit card fraud detection**
> Roya Amiri and Sardar Jaf, School of Computer Science and Engineering, University of Sunderland.
> Manuscript under review.

The study holds the graph topology fixed and varies the model architecture: the inverse of
Amiri and Jaf (2026a), which fixed the architecture (GATv2) and varied the topology. Two hybrid
architectures are compared with a GATv2-only and an LSTM-only baseline on three graph
construction strategies and two datasets, under the same group-aware evaluation protocol.

| Architecture | Idea |
|---|---|
| **GATv2 baseline** | Two-layer GATv2 on the transaction graph |
| **Sequential LSTM→GAT** | A per-card LSTM encodes each transaction's history (earlier transactions only); GATv2 then runs on the LSTM output |
| **Parallel LSTM‖GAT** | LSTM and GATv2 read the same input independently; per-node cross-attention fusion with zero-initialised value projections, so training starts as the GATv2 baseline |
| **LSTM-only** | The LSTM branch with a classification head and no graph |

Graph strategies (from Amiri and Jaf 2026a, 2026b): **multi-relation temporal**, **hybrid structural-similarity** (FAISS) and **intra-group**.
Datasets: **Sparkov** (dense graphs, mean node degree 9.2) and **IBM TabFormer** (sparse, 4.6).

## Main results

F1 difference from the GATv2 baseline, in percentage points, with 95 per cent paired cardholder-level cluster-bootstrap intervals (Table 4 of the paper):

| Strategy | Sparkov Sequential | Sparkov Parallel | IBM Sequential | IBM Parallel |
|---|---|---|---|---|
| Multi-relation | +2.6 (1.7, 3.6) | −0.3 (−1.3, 0.6) | +5.1 (4.4, 5.9) | +4.0 (3.3, 4.8) |
| Hybrid structural-similarity | +5.9 (4.5, 7.4) | +3.8 (2.4, 5.1) | +6.4 (5.5, 7.4) | +8.2 (7.2, 9.2) |
| Intra-group | +3.5 (2.6, 4.5) | +1.6 (0.6, 2.5) | +6.5 (5.6, 7.5) | +6.7 (5.8, 7.8) |

- The gains are concentrated in frauds that follow an earlier fraud on the same card; the hybrids do not consistently improve detection of the first fraud on a card (Tables 5–6).
- Shuffling each card's history lowers the Sequential architecture's F1 in every configuration, so chronological order contributes to its gain (Table 7).
- On IBM, training takes about 56 minutes for the LSTM-containing models against 1.3 minutes for GATv2 (Table A2).

The results describe offline batch classification: graph edges are undirected, so information from later transactions can reach earlier ones through message passing.

## Reproducing the paper

Open **[`notebooks/paper_reproduction.ipynb`](notebooks/paper_reproduction.ipynb)** in Google Colab (A100 GPU recommended) and run it from top to bottom. It produces every table and figure of the paper; results are kept on Google Drive, so the sections can be run on different days.

| Paper | Produced by | Output |
|---|---|---|
| Tables 1–3 | `run_fixed.py`, `analysis/cluster_bootstrap.py` | `outcomes_fixed/<dataset>/runs.csv`, `cluster_ci.csv` |
| Table 4, Figures 5–7 | `analysis/cluster_bootstrap.py`, `analysis/make_figures.py` | `cluster_paired.csv`, `paper_figures/` |
| Tables 5–6, matched recall | `analysis/burst_stratification.py --cluster cardholder` | `burst_groups_72h.csv`, `burst_paired_72h_cardholder.csv`, `burst_equal_recall_72h.csv` |
| Table 7 | `run_fixed.py --ablation …`, `analysis/compare_variants.py` | `outcomes_ablation/<ablation>/<dataset>/variant_vs_main.csv` |
| Tables A1–A2 | `run_fixed.py --graph-stats --outdir outcomes_cost` | `outcomes_cost/<dataset>/graph_stats.csv`, `runs.csv` |
| All tables as CSV | `analysis/make_tables.py` | `paper_tables/` |

From a terminal, the main experiments are:

```bash
pip install -r requirements.txt
python run_fixed.py --dataset sparkov --data /path/to/sparkov_folder --seeds 42   # fraudTrain.csv, fraudTest.csv
python run_fixed.py --dataset ibm --data /path/to/reduced_dataset.parquet --seeds 42
python analysis/cluster_bootstrap.py --dataset sparkov
python analysis/cluster_bootstrap.py --dataset ibm
python analysis/make_tables.py
python analysis/make_figures.py
```

`python tests/test_ablations.py` checks the ablation code on synthetic tensors (CPU, under a minute).

## Data

Both datasets are synthetic and publicly available:
- **Sparkov**: [Credit card transactions fraud detection dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (Shenoy 2020), files `fraudTrain.csv` and `fraudTest.csv`.
- **IBM TabFormer**: [synthetic credit card transactions](https://github.com/IBM/TabFormer) (Padhi et al. 2021), as a parquet file.

Pre-processing and down-sampling are those of Amiri and Jaf (2026a): Sparkov to an 18.4 per cent fraud rate (52,394 transactions), IBM to a 1:10 ratio (327,327 transactions, 9.09 per cent fraud).

## Corrected implementation (branch `claude/project-thread-ql4xb2`)

[`CORRECTIONS.md`](CORRECTIONS.md) documents four implementation issues found after the runs above, and opt-in corrections for them (`run_fixed.py --corrections all`), with tests (`tests/test_corrections.py`) and a Colab notebook (`notebooks/corrected_runs.ipynb`). The issues are: the Sparkov edge order, the Sparkov amount-average look-ahead, the IBM train/test feature mismatch, and history features computed after down-sampling. Corrected results go to `outcomes_corrected*/`; the results above are not changed.

## Revised temporal protocol (branch `claude/project-thread-ql4xb2`)

[`TEMPORAL_PROTOCOL.md`](TEMPORAL_PROTOCOL.md) describes an enhanced protocol for this study. It uses a chronological 70/15/15 split, keeps every transaction and samples only the training targets (1:10 or 1:20), builds LSTM histories from full card histories, uses causal past-to-present graphs, and evaluates at the natural fraud prevalence. Entry point: `run_temporal.py`. Tests: `tests/test_temporal.py`. Colab: `notebooks/temporal_protocol.ipynb`. Its results go to `outcomes_temporal*/` and are not comparable with the results above.

## Repository structure

```
run_fixed.py              trains and evaluates all models (main runs, ablations, cost measurements)
ablations.py              shuffled-history, MLP-encoder and concatenation ablations; cost meter
ibm/, sparkov/            per-dataset configuration, data loading, graph construction and models
  config.py, utils.py, gatv2_model.py     released code of Amiri and Jaf (2026a), unchanged
  fixes.py                                corrections applied at run time (see below)
  lstm_gat_sequential_model.py            Sequential LSTM→GAT
  lstm_gat_parallel_model.py              Parallel LSTM‖GAT
lstm_solo/                LSTM-only model, per dataset
analysis/
  cluster_bootstrap.py    cardholder-level cluster bootstrap (Tables 2–4)
  burst_stratification.py first fraud versus within-burst fraud (Tables 5–6)
  compare_variants.py     ablation and variant runs against the main runs (Table 7)
  make_tables.py          all tables as CSV files
  make_figures.py         Figures 5–7
  stats.py, rebuild_runs.py   helpers used by run_fixed.py
notebooks/
  paper_reproduction.ipynb    reproduces the paper
account_level/            account-level model and notebook (not part of the paper; see its README)
money_flow_aml/           follow-up study: directed money-flow graphs on IBM AML (not part of the paper; see its README)
tests/                    checks for the ablation code
```

## Differences from the released code of Amiri and Jaf (2026a)

The files copied from the earlier study (`config.py`, `utils.py`, `gatv2_model.py`) are unchanged. The corrections below are applied at run time from `ibm/fixes.py` and `sparkov/fixes.py`, and every architecture uses them:

- **IBM card key.** In IBM, `Card` is an index of a user's cards, so `Card` alone merges the cards of different users. Graph edges and LSTM sequences use the user–card pair instead (`--no-card-uid` restores the original key).
- **IBM attention operator.** The IBM baseline uses GATv2Conv, like the hybrids and the Sparkov baseline (`--no-gatv2conv` restores GATConv).
- **Early stopping** is applied in every cross-validation fold.
- **Parallel fusion** normalises its attention over the two sources within each node; its value projections are zero-initialised.
- **Low-memory IBM loading** reads only the down-sampled rows; the resulting data are identical to the original loader's.

Optional section 6 of the notebook evaluates the first two corrections separately.

## Citation

If you use this code, please cite the paper (manuscript under review; the reference will be updated on publication) and the study it builds on:

```bibtex
@unpublished{amiri_jaf_fixed_topology,
  author = {Amiri, Roya and Jaf, Sardar},
  title  = {Fixed Topology, Variable Architecture: A controlled study of sequential and parallel
            {LSTM--GAT} hybrids for credit card fraud detection},
  note   = {Manuscript under review},
  year   = {2026}
}

@article{amiri_jaf_2026a,
  author  = {Amiri, Roya and Jaf, Sardar},
  title   = {Isolating graph topology from model architecture in {GNN}-based fraud detection: an empirical framework},
  journal = {Big Data and Cognitive Computing},
  volume  = {10},
  number  = {9},
  pages   = {294},
  year    = {2026},
  doi     = {10.3390/bdcc10090294}
}
```

## Licence

See [LICENSE](LICENSE).
