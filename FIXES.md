# Corrections branch: `fix/hybrid-corrections`

This branch fixes the problems found in the code review of this repository.
**`main` is left exactly as it was**, including the saved outputs in
`notebooks/run_all_colab.ipynb`. Those outputs are the reference results.
Corrected runs write only to `outcomes_fixed/`, never to `outcomes/`.

The three files copied from the original project (`config.py`, `utils.py`,
`gatv2_model.py`, in both `ibm/` and `sparkov/`) are **still byte-identical**
to the published code. Corrections to inherited behaviour are applied from
`ibm/fixes.py` at run time and are opt-in.

## What changed

| ID | Problem | Fix | Where |
|---|---|---|---|
| H1 | Parallel fusion softmax ran across all N nodes, so each node's LSTM weight was about 1/N (LSTM effectively unused) | Per-node attention over the two sources (GAT, LSTM); value projections zero-initialised, so training still starts as plain GATv2; mean LSTM attention is recorded in `fusion.last_lstm_weight` | `ibm/` and `sparkov/lstm_gat_parallel_model.py` |
| H2 | IBM LSTM sequences grouped by `Card` (a per-user index) mixed many users | Sequence builder reads `cfg.SEQ_GROUP_KEY` if set; the fixed IBM config uses `card_uid` = `User_Card`. Without it, the original behaviour is unchanged | IBM sequential, parallel and LSTM-only |
| H3 | IBM LSTM loops only early-stopped in fold 1 | `break` now runs in every fold | IBM sequential, parallel and LSTM-only |
| H4 | Comment credited the `pos_weight` cap of 20 with fixing a collapse; after downsampling neg/pos is 10 or 4.4, so the cap never binds | Comment corrected; behaviour unchanged | all six LSTM training loops |
| 10 | IBM graph used `Card` for card chains and intra_group groups | `IBMFraudConfigFixed` uses `card_uid`; the other multi-relation relations (User, Merchant Name, MCC) are kept exactly as in the released config. Runs made before 30 Nov 2026 13:50 omitted the MCC relation by mistake and should be re-run for multi_relation and hybrid | `ibm/fixes.py` |
| 3 | IBM baseline (`gatv2_model.py`) uses `GATConv`, while the hybrids use `GATv2Conv` | `patch_gatv2_module()` builds the baseline with `GATv2Conv` (like-for-like comparison) | `ibm/fixes.py` |
| 4 | `utils.train_loop` only early-stopped in fold 1 (baseline and account models) | `train_loop_fixed` | `ibm/fixes.py` |
| H6 | Account results had no reference point | Runner reports all-fraud F1 and a logistic-regression baseline on the same account features and split | `run_fixed.py` |
| 5 | No uncertainty or paired tests | Several seeds; bootstrap 95% CIs per run; paired bootstrap CI for (model − baseline) and exact McNemar test on the same test transactions; parameter counts | `run_fixed.py`, `analysis/stats.py` |

On synthetic data in the IBM schema, the card-key fix reduced isolated nodes in
the intra_group graph from 89.1% to 0.1%, and the largest number of users in one
LSTM sequence from 115 to 1. The fixed parallel model put a mean attention weight
of about 0.72–0.82 on its LSTM source, against about 1e-5 before. These are code
checks on synthetic data, not results.

## Low-memory IBM loading

`run_fixed.py` loads IBM with `fixes.load_and_preprocess_lowmem`. The original
`utils.load_and_preprocess` parses text, dates and times for all 24.4M rows
before down-sampling, which can exceed standard Colab RAM (the run stops with
`^C` right after `Loaded: 24,386,834 transactions`). The low-memory loader reads
only the label column, reproduces the original sampling calls exactly, reads
just the sampled rows, then runs the original function on them with
down-sampling switched off. Its output is identical to the original
(`assert_frame_equal`, exact, on parquet and CSV, two seeds). Peak data memory
is roughly that of one parquet row group plus the label column.

## Not changed on this branch (needs a design decision first)

- **H5: sequences built after downsampling.** A proper fix builds each card's
  sequence from all of its transactions (label-free) and scores only the sampled
  nodes. For IBM that means running the LSTM over far more rows than the 327k
  sampled ones, so it needs a decision on scale and compute.
- **Issues 1, 5, 6, 7, 9 from the verification report** (Sparkov sort key,
  downsampling before graph construction, bidirectional edges, user-average
  features, code-dominated similarity edges) live in the copied `utils.py` and
  apply to the published paper too. They should be handled as sensitivity
  experiments together with the original repository.
- **Account model redesign** (prospective features before a cutoff, labels after).

## How to run

```bash
git checkout fix/hybrid-corrections
pip install -r requirements.txt
# IBM: all models, 3 seeds (42,43,44), corrections on
python run_fixed.py --dataset ibm --data /path/to/reduced_dataset.parquet
# Sparkov: folder containing fraudTrain.csv and fraudTest.csv
python run_fixed.py --dataset sparkov --data /path/to/sparkov_folder
# subsets
python run_fixed.py --dataset ibm --data X --models baseline,seq --strategies intra_group --seeds 42
# isolate one correction: keep the original IBM card key, or the original GATConv baseline
python run_fixed.py --dataset ibm --data X --no-card-uid
python run_fixed.py --dataset ibm --data X --no-gatv2conv
# code check only (few epochs, 2 folds; results meaningless)
python run_fixed.py --dataset ibm --data X --quick --seeds 42
```

Colab:

```python
!git clone -b fix/hybrid-corrections https://github.com/Roya62/hybrid-gnn-lstm-fraud.git
%cd hybrid-gnn-lstm-fraud
!pip install -q -r requirements.txt
!python run_fixed.py --dataset ibm --data /content/drive/MyDrive/reduced_dataset.parquet --seeds 42,43,44
```

Rough cost: the full IBM grid is 5 models, 3 strategies and 3 seeds (about 33
pipelines, each with 5 folds). Start with one seed, or `--models baseline,seq,par`.

## Burst-detection test (paper Section 5 limitation)

`analysis/burst_stratification.py` splits fraudulent test transactions by
their position on the card (real card ID; time order):

| Group | Definition |
|---|---|
| `first_fraud_on_card` | no earlier fraud on the same card |
| `in_burst` | an earlier fraud on the same card within `--window-hours` (default 72) |
| `repeat_after_gap` | an earlier fraud on the same card, longer ago |

It reports recall, Wilson 95% CI and mean probability per group and model, plus
paired differences (Sequential minus each other model). Those use a **cluster
bootstrap over cards**, since frauds in one burst are not independent, and an
exact McNemar test per group. It also reports the false-positive rate on
legitimate transactions shortly after a fraud. Labels are used only after
prediction.

The hypothesis is supported if the Sequential model's advantage sits mainly in
`in_burst` and is small for `first_fraud_on_card`. Run it on corrected models
only: before H1 the parallel model's LSTM was effectively unused, so the old
Sequential-versus-Parallel gap was LSTM versus no LSTM. The `first_fraud_on_card`
group is small (roughly one per fraudulent card in the test set), so expect
wide intervals there. Try at least two windows, for example 24 h and 72 h.

```bash
python run_fixed.py --dataset ibm --data X --models baseline,seq,par,lstm_only --seeds 42,43,44
python analysis/burst_stratification.py --dataset ibm --window-hours 72
python analysis/burst_stratification.py --dataset ibm --window-hours 24
```

## Outputs (`outcomes_fixed/<dataset>/`)

| File | Contents |
|---|---|
| `runs.csv` | One row per model × strategy × seed: F1, precision, recall, FNR, ROC-AUC, PR-AUC with bootstrap 95% CI; threshold; test size; parameter count; fusion LSTM weight (parallel model); runtime |
| `summary_mean_sd.csv` | Mean, SD and count across seeds |
| `paired_vs_baseline.csv` | Each hybrid / LSTM-only model minus the GATv2 baseline on the same test transactions: difference with 95% CI, McNemar counts and p-value |
| `account_reference_baselines.csv` | Account prevalence, all-fraud F1, logistic-regression ROC-AUC / PR-AUC |
| `predictions/*.npz` | Per-transaction test probabilities, threshold and test index, for later analyses |
| `run_settings.json` | Which corrections were active |
| `test_meta_seed*.csv.gz` | Real card ID, time and label per test transaction (for the burst test) |
| `burst_groups_<W>h.csv`, `burst_paired_<W>h.csv`, `burst_equal_recall_<W>h.csv` | Burst-test results (written by `analysis/burst_stratification.py`) |

The usual diagnostic plots from `save_results_plots` also go to `outcomes_fixed/`.

## Reviewer revision (30 Nov 2026)

New, all writing to separate folders (`outcomes_fixed` is never modified; `run_fixed.py`
refuses to write a variant run there):

- `ablations.py` + `run_fixed.py --ablation`: `shuffled_history` (per-target histories of
  earlier transactions in random order, target last, no future access; with no shuffling it
  reproduces the main runs' causal LSTM exactly, see `test_ablations.py`), `concat_fusion`
  (Parallel: concatenation + linear layer instead of cross-attention), `mlp_encoder`
  (Sequential: per-node MLP instead of the LSTM).
- `run_fixed.py` records training minutes, test-inference seconds and peak GPU memory for
  every run; `--graph-stats` saves nodes/edges/mean degree of every graph; `--outdir`.
- `analysis/cluster_bootstrap.py`: cardholder-level cluster bootstrap for the main results.
- `analysis/compare_variants.py`: variant vs main run, paired cardholder-level cluster bootstrap.
- `analysis/burst_stratification.py --cluster cardholder`: Table 6 with IBM users as clusters.
- `notebooks/reviewer_revision_colab.ipynb`: all runs in order.
