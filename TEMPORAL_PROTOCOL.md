# Revised experimental protocol (temporal) for the LSTM–GAT study

Branch `claude/project-thread-ql4xb2`. Entry point: `run_temporal.py`. Code: `temporal/`.
Tests: `tests/test_temporal.py`. Colab: `notebooks/temporal_protocol.ipynb`.

This is an **enhanced protocol for the unpublished LSTM–GAT study**. It does not replace the
protocol of the submitted results (`run_fixed.py`, `outcomes_fixed/`) or that of Amiri and Jaf
(2026a), and it does not modify either. Results go only to folders whose name contains
`temporal` (`outcomes_temporal_r10/`, `outcomes_temporal_r20/`, …). The implementation
corrections in `CORRECTIONS.md` (real-time ordering and causal history features) are always
on in this protocol.

**Status:** the code is implemented and tested on synthetic data. **No experiment on the real
datasets has been run yet.** Every number in Section 8 is a timing measurement, not a result.

---

## 1. Summary of the changes

| Requirement | Implementation |
|---|---|
| Temporal holdout | All transactions are sorted by real time. A chronological 70/15/15 split is cut at timestamp boundaries, so every training transaction is strictly earlier than every validation transaction, and every validation transaction strictly earlier than every test transaction. The run stops with an error if a partition has fewer than 100 frauds (`--min-fraud`). |
| Time-aware validation | One forward-chaining holdout replaces random group-wise 5-fold CV: the model is trained on the training period, early-stopped on the validation period and thresholded on it, then tested once on the test period. Seeds replace the 5-model ensemble. |
| No deletion of transactions | Every transaction stays in the data, the histories and the graphs. Only the **training targets** (the transactions whose loss is computed) are sampled. |
| Historical features before sampling | The history features (time since the card's previous transaction, amount relative to the account's earlier average) are computed on all transactions, from earlier transactions only (`CORRECTIONS.md`, `causal_features` + `presample_features`). |
| Target sampling 1:10 / 1:20 | Each epoch: every training-period fraud plus 10 (or 20) legitimate training-period transactions per fraud, re-drawn every epoch (`--ratio`, `--fixed-targets`). |
| Class weighting | None by default, on top of the sampling (`--class-weight none|sqrt|balanced`). |
| Full transaction history for the LSTM | Each transaction's LSTM input is its window of the card's preceding transactions plus itself. The window includes transactions that are not targets, and transactions of earlier periods. |
| No future information | Graph edges point only from earlier to later transactions. LSTM windows contain only earlier transactions. Encoders and scalers are fitted on the training period only. Tests confirm that changing every transaction after a time point leaves every score before it unchanged. |
| Natural-prevalence evaluation | Validation and test are not sampled. The threshold maximises F1 on the full validation period and is then applied unchanged to the full test period. Reported: precision, recall, F1, FPR, AP and AUC-ROC, plus TP/FP/FN/TN and prevalence. |
| Fair comparison | The same data, split, features, graphs, target draws (same seed means the same draws, epoch by epoch, for every model), epoch budget, early-stopping rule, threshold rule and metrics for GATv2, Sequential LSTM→GAT, Parallel LSTM‖GAT, LSTM-only and MLP. |
| Mini-batch training | Batches of targets with their exact 2-hop past neighbourhood (Section 4). |

---

## 2. Data and split

- **Rows.** Sparkov: all 1,852,394 transactions (`fraudTrain.csv` + `fraudTest.csv`). IBM: every
  row of the input file, which holds 24,386,834 transactions. The original release has 24,386,900;
  the 66 missing rows are exact repeats of rows that are kept, and none is a fraud
  (`notebooks/pre_run_checks.ipynb`). `--user-fraction f` keeps a
  random share f of IBM users with **all** their transactions. This is an option if the full data
  is too costly (Section 8). It keeps complete histories and the natural fraud rate, but the
  merchant relations become sparser.
- **Order.** Transactions are sorted by time, with ties broken by original row order. Node ids
  are chronological, so "earlier" means "smaller node id" throughout. Times are to the second
  on Sparkov and to the minute on IBM. Tied transactions are ordered by row: the first of a tie
  can be seen by the second, not the other way round.
- **Split.** The cut points are at 70 and 85 per cent of the transactions, each moved back to the
  first transaction of its timestamp. `split_summary.csv` reports each partition's size, number
  of frauds, fraud rate and time range. If a partition has too few frauds, change
  `--train-frac` and `--val-frac`.
- **Account keys.** Sparkov uses `cc_num`. IBM uses the user–card pair for LSTM sequences and
  intra-group edges (as in `outcomes_fixed`), and the user as the bootstrap cluster.
- **Preprocessing.** Categorical encoders and numerical scalers are fitted on all
  training-period transactions (label-free statistics) and applied to every transaction.
  Semantics are identical to the original fold preprocessors (tested): unseen categories get
  the unknown code.
- **Feature set.** As in `outcomes_fixed`, with the corrected history columns. On **IBM, `Year`
  is excluded by default** (`--exclude-features none` keeps it). Under a chronological split,
  every test year lies outside the training range, so the scaled Year value of every test
  transaction is an extrapolation and a likely source of spurious drift effects. Month, day,
  hour and weekday features are kept.

---

## 3. Causal graph construction

The three strategies keep their rules and parameters (relations, k, FAISS k and HNSW settings,
intra-group window, similarity threshold, sub-relation) with these adaptations, which are needed
to stop information flowing from later to earlier transactions:

| Original | Revised |
|---|---|
| Undirected edges | Directed edges from earlier to later: a transaction aggregates only from its past |
| k nearest temporal neighbours on both sides within a relation group | The k preceding transactions of the group |
| Relation groups thinned to `max_group_size` (a memory cap of the original builder) | No thinning: each node already has at most k incoming edges per relation |
| Hybrid: FAISS k-NN over the nodes of one split | k most similar **earlier** transactions. The index grows in chronological blocks (Sparkov 10,000, IBM 50,000 transactions); a block is searched before it is added. Transactions in the same block are not candidates for each other, an approximation that small blocks keep minor |
| Intra-group: cosine top-k within a random sample of 200 (Sparkov) / 150 (IBM) transactions of the card | Top-k by cosine (> 0.5) among the card's preceding 200 / 150 transactions |
| Self-loops stored | Not stored; GATv2Conv adds them |

The graph is built once over all transactions and shared by all models and seeds. It is cached
in `graphs/<strategy>.npz`. `graph_stats.csv` reports the in-degree per partition.
**Consequence for the thesis:** these topologies are causal variants of those of Amiri and Jaf
(2026a), so the GATv2 baseline no longer reproduces the published numbers.

---

## 4. Mini-batches, LSTM histories and exactness

- A batch holds training targets (512 for GATv2 and MLP, 256 for models with an LSTM). The model
  receives the 2-hop **past** neighbourhood of the targets: their incoming edges and those of
  their in-neighbours. This is exactly the receptive field of the two-layer GAT.
- The test checks that each score is identical whether a transaction is scored alone, in a small
  batch or in one batch with every node (the full graph).
- **LSTM history window (`--seq-window`, default 32).** Each node in the neighbourhood is
  encoded by the LSTM from its card's preceding transactions plus itself. The LSTM output at the
  last position becomes its representation.
  - The original runs encoded up to 200 (Sparkov) or 150 (IBM) transactions, cut into fixed
    chunks. In the original, a transaction's history length depended on its position within
    its chunk.
  - Here every transaction gets its own sliding window, but a shorter one. The cap is a cost
    trade-off: the LSTM runs over the window of every node in a 2-hop neighbourhood.
  - A run with `--seq-window 64` is a natural sensitivity check.
- The model classes are the original ones, unchanged, with the same hyperparameters (and
  GATv2Conv on IBM). Only their LSTM helper is replaced by a vectorised version, which the test
  checks for equality with the original.
- The MLP class is copied unchanged from Amiri and Jaf (2026a). Their repository is not
  imported or modified.

---

## 5. Training

- AdamW (learning rate 10⁻³, weight decay 10⁻⁴), CosineAnnealingWarmRestarts stepped once per
  epoch, gradient clipping 1.0, and mixed precision on IBM, all as in the original runs.
- One epoch is one pass over the sampled targets. There are at most 30 epochs, with early
  stopping after 5 epochs without improvement (`--max-epochs`, `--patience`).
- **Early stopping** monitors validation AP on all validation frauds plus a share of legitimate
  validation transactions: all of them on Sparkov, 5 per cent on IBM (`--monitor-legit-fraction`).
  The legitimate ones are weighted by 1/share, so the monitored AP estimates the
  natural-prevalence AP. The threshold uses the **full** validation set.
- **Class weighting.** The 1:10 sampling already raises the training fraud rate from about 0.5
  per cent (Sparkov) and 0.12 per cent (IBM) to 9 per cent. Adding pos_weight = 10 (the original
  scheme) would treat the classes as 1:1, which over-compensates. Because the threshold is tuned
  on validation, no extra weight is used by default; `sqrt` and `balanced` are available.

---

## 6. Evaluation and outputs

`outcomes_temporal_r<ratio>/<dataset>/`:

| File | Content |
|---|---|
| `runs.csv` | One row per model, strategy and seed: test precision, recall, F1, FPR, AP, AUC, TP/FP/FN/TN, prevalence; validation metrics; threshold; epochs; parameters; times; peak GPU memory |
| `predictions/<model>_<strategy>_seed<seed>.npz` | Test labels, probabilities, threshold and node ids, plus the validation probabilities |
| `test_meta_seed<seed>.csv.gz` | Node id, card, time and label of each test transaction |
| `history/…csv` | Loss and monitored AP per epoch |
| `split_summary.csv`, `graph_stats.csv`, `run_settings.json` | The split, the graphs and every setting |

The prediction and metadata files use the format of `outcomes_fixed`, so
`analysis/cluster_bootstrap.py --outdir …` gives cardholder-level confidence intervals and
paired differences against GATv2 (F1, precision, recall).
`analysis/burst_stratification.py --root …` gives the first-fraud versus within-burst analysis.
LSTM-only and MLP have strategy `none`.

---

## 7. Assumptions and limitations

1. **Labels.** The labels of all training-period transactions are assumed to be known when
   training ends. Label delay is not modelled; no gap is left between periods.
2. **One split.** Results describe one train/validation/test period. Drift between periods
   affects all models alike, but rankings may differ in other periods. A rolling-origin
   evaluation would address this at several times the cost.
3. **Approximations.** The history window cap (Section 4) and the k-NN block approximation
   (Section 3).
4. **Comparability.** Numbers are not comparable with `outcomes_fixed` or Amiri and Jaf (2026a):
   the protocol, prevalence and topology all differ. Comparisons are valid within this protocol.
5. **No ablations yet.** The ablations (shuffled history, MLP encoder, concatenation) have not
   been ported to this protocol.

---

## 8. Computational feasibility

**Measured in this environment** (4 CPU cores, no GPU) on a synthetic IBM-shaped dataset of
5,052,140 transactions: 400 users, about 4,000 transactions per card, 30 years. This is about
one fifth of the real IBM data. The real Sparkov (1.85M rows) is smaller than this test set.

| Step | 5.05M rows (measured) | Full IBM, 24.4M rows (extrapolated) |
|---|---|---|
| Loading and history features | 21 s, 4.1 GB peak RAM | about 2 min, about 20 GB peak RAM |
| Split, preprocessing, card sequences | 5 s | under 1 min |
| Multi-relation graph | 17 s, 18.3M edges | about 1.5 min, about 90M edges |
| Intra-group graph (CPU; faster on GPU) | 63 s, 33.1M edges | about 5 min, about 160M edges |
| Hybrid causal k-NN (FAISS HNSW, CPU) | 302 s | about 30–45 min on 4 cores; less with Colab's 12 cores. It grows slightly faster than linearly. Built once, then cached |

Training cost depends on the GPU and cannot be measured here. On CPU, one training step of the
Sequential model took 1.8 s (multi-relation) and 5.2 s (intra-group). The GATv2, LSTM-only and
MLP models took 0.005–0.11 s per step. Expect the LSTM hybrids to cost 10 to 30 times less on an
A100. The epoch size depends on the number of training frauds, not on the dataset size: on full
IBM, roughly 220,000 targets at 1:10 and 420,000 at 1:20.

**What this means:**
- **Sparkov** is feasible for all models, strategies and both ratios.
- **Full IBM** is feasible in memory on a High-RAM runtime. The bottleneck is the LSTM hybrids:
  every target needs LSTM windows for its whole 2-hop neighbourhood, and the final scoring of
  about 7.3M validation and test transactions repeats this.
- Expect hours of A100 time per hybrid run on the intra-group and hybrid strategies, and tens of
  GPU-hours for the complete grid (5 models, 3 strategies, 2 ratios).
- **Run `--estimate` first** (Section 9). It measures the real seconds per step, per epoch and
  for the final scoring on your GPU and writes `estimate.csv`.
- **If the full grid is too costly**, the options in order of preference are:
  1. run 1:20 only for GATv2 and the best hybrid;
  2. `--seq-window 16`;
  3. `--user-fraction 0.5` on IBM, which keeps complete histories and the natural prevalence.

---

## 9. Running it

Colab: `notebooks/temporal_protocol.ipynb` (A100, High-RAM). From a terminal:

```bash
git checkout claude/project-thread-ql4xb2
pip install -r requirements.txt
python tests/test_temporal.py --smoke          # about 3 min on CPU

# 1. feasibility: times every model and strategy on your hardware (no training)
python run_temporal.py --dataset sparkov --data /path/to/sparkov_folder --estimate
python run_temporal.py --dataset ibm --data /path/to/full_ibm.parquet --estimate

# 2. main runs, ratio 1:10 and 1:20 (all five models, all three strategies)
for r in 10 20; do
  python run_temporal.py --dataset sparkov --data /path/to/sparkov_folder --ratio $r --seeds 42
  python run_temporal.py --dataset ibm --data /path/to/full_ibm.parquet --ratio $r --seeds 42
done

# 3. intervals and paired differences vs GATv2; first fraud vs within-burst
for r in 10 20; do for d in sparkov ibm; do
  python analysis/cluster_bootstrap.py --dataset $d --outdir outcomes_temporal_r$r/$d
  python analysis/burst_stratification.py --dataset $d --window-hours 72 --cluster cardholder --root outcomes_temporal_r$r
done; done

# optional: more seeds; a longer LSTM history; IBM user sample; keep IBM Year
python run_temporal.py --dataset sparkov --data ... --seeds 43,44 --resume
python run_temporal.py --dataset sparkov --data ... --seq-window 64
python run_temporal.py --dataset ibm --data ... --user-fraction 0.5
python run_temporal.py --dataset ibm --data ... --exclude-features none
```

Add `--resume` to continue after an interruption. Cached graphs are reused automatically.

---

## 10. Tests (`tests/test_temporal.py`)

| Check | What it proves |
|---|---|
| Split | Train < validation < test strictly in time, ties never cut, 70/15/15, too few frauds refused |
| Data | No transaction deleted. History features equal a brute-force computation from earlier transactions of the full data. Preprocessing equals the original fold preprocessors fitted on the training period, and changing later data never changes it. The IBM user sample keeps complete histories with unchanged features |
| Graphs | Every edge goes from earlier to later for all strategies on both datasets. A transaction's incoming edges do not change when later transactions change. Relation chains, intra-group similarity edges and causal k-NN match brute-force references |
| Sampling | Every training fraud and ratio × legitimate targets come from the training period only and are re-drawn each epoch. The validation monitor is weighted back to the natural prevalence |
| LSTM windows | A window holds the transaction and its predecessors on the card. The vectorised runner equals the models' own LSTM loop |
| Models (all five, both datasets) | Mini-batch scores equal full-graph scores. **Changing every transaction after a time point leaves all earlier scores unchanged** (no leakage through features, graph or LSTM). Two deliberately injected leaks, undirected edges and a future transaction in the LSTM window, are caught by this check |
| `--smoke` | `run_temporal.py --quick` runs every model and strategy on both datasets, and `cluster_bootstrap.py` reads its outputs |
