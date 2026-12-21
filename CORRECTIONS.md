# Implementation corrections (branch `claude/project-thread-ql4xb2`)

This file records every change made on this branch, why it was made, and what it is
expected to change in the results. It also lists the issues that were found but **not**
changed, because changing them would alter the study's methodology and needs the author's
approval first.

**Status.** These are corrections to the unpublished LSTM–GAT study only. The results in
`outcomes_fixed/`, the files copied from Amiri and Jaf (2026a) (`config.py`, `utils.py`,
`gatv2_model.py`) and the separate repository of the published study are not modified. Every
correction is opt-in through `run_fixed.py --corrections`. Without that option the code path
is the one that produced `outcomes_fixed/`, and a test checks that this path still returns
the same data as before.

---

## 1. Classification of the issues

### 1.1 Confirmed implementation bugs (corrected on this branch)

| ID | Issue | Where | Correction |
|---|---|---|---|
| **B1** | **Sparkov ordering key is not time.** `timestamp` is a row number assigned *after* sorting by card and then time (`utils.load_and_preprocess`). It is used as `SORT_KEY_COLS`, so the merchant, category and ZIP chains and the global temporal edges of the multi-relation graph (and the hybrid graph, which contains it) follow **card order**, not chronological order. The manuscript describes them as temporal edges. | `sparkov/utils.py`, `sparkov/config.py` | `chrono_order` |
| **B2** | **Sparkov `amt_to_avg` looks ahead.** It divides the amount by the card's mean over *all* its transactions, including later ones. It is computed once on the whole dataset before any split, which contradicts the manuscript's statement that group-level aggregate features are fitted on training transactions only. | `sparkov/utils.py` | `causal_features` |
| **B3** | **IBM user-average features differ between training and evaluation.** `user_avg_amount`, `amount_over_user_avg` and `amount_minus_user_avg` use per-user means fitted on the training fold. The split is by user, so every validation and test user is unseen and receives the global training mean: the three features are constant on every validation and test row, while they carry per-user information in training. The test shows this on synthetic data. | `ibm/utils.py` (`add_user_spending_features`, `run_test_ensemble`) and the copies in the model files | `causal_features` |
| **B4** | **History features are computed after label-dependent down-sampling.** On Sparkov, about 2.3 per cent of legitimate transactions are kept (1.8M dropped), and *then* `trans_time_diff` and `amt_to_avg` are computed. The time since the card's previous transaction is therefore the time since the previous *retained* transaction. Frauds, which are all kept, appear minutes apart, while legitimate transactions appear days apart. The feature encodes the sampling, which depends on the label, rather than the card's real history. The IBM user averages are also computed on the down-sampled rows. | `sparkov/utils.py`, `ibm/utils.py` | `presample_features` |

### 1.2 Methodological limitations (not changed: need approval)

| ID | Limitation | Why it is not changed here |
|---|---|---|
| **L1** | The **LSTM sequences and graph neighbourhoods** are built from the down-sampled rows. A card's sequence therefore contains its frauds but only about 2 per cent (Sparkov) or 1 per cent (IBM) of its legitimate transactions. This context is enriched in fraud, which may favour the within-burst gains reported in Tables 5–6. | Correcting it means building sequences and graphs from the full transaction history (1.85M or 24.4M rows), or changing the sampling design. That is a new methodology with a large compute cost. |
| **L2** | **Evaluation at an artificial prevalence** (18.4 and 9.09 per cent fraud). Precision and F1 depend on prevalence, so they are not those of a deployment setting. | Re-weighting or evaluating on a natural-prevalence test set changes the reported metrics and their meaning. |
| **L3** | **The split is not temporal.** Training and test cards cover the same period (the abstract's "chronological evaluation protocol" is inaccurate; Section 3.5 is correct). | A temporal holdout is a different protocol and would break the comparison with Amiri and Jaf (2026a). |
| **L4** | **Undirected edges** let information from later transactions reach earlier ones. This is already acknowledged in the manuscript as offline batch classification. | Directed (causal) graphs change the topology the study holds fixed. |
| **L5** | **IBM calendar features** (`Year`, `Month`, `Day`) are model inputs. With a non-temporal split, the model can learn period-specific fraud rates. | Removing features changes the feature set of the published baseline. |

### 1.3 Optional improvements (not implemented)

- **O1.** `trans_time_diff` is 0 for a card's first transaction, which is the same value as an immediate repeat. A separate "no previous transaction" indicator would remove the ambiguity. This changes the feature set.
- **O2.** The main runs use one seed (42). The split, folds and down-sampling depend on the seed, so several seeds would show how stable the differences are.
- **O3.** Ties in time are broken by row position (Sparkov times are to the second, IBM times to the minute). This is deterministic, but the order of tied transactions is arbitrary.

### 1.4 Manuscript text (no code change)

- Abstract: "identical chronological evaluation protocol" → group-aware protocol (L3). Two sentences are truncated ("…protocol with The Sequential…", "…at a matched recall of 0.80 indicate that…").
- Section 3.3: "All group-level aggregate features are fitted on training transactions only" is not true for Sparkov `amt_to_avg` in the original runs (B2).
- Section 3.3: the configurations use 23 model features on Sparkov (7 categorical, 16 numerical) and 20 on IBM (3 high-cardinality, 2 low-cardinality, 15 dense), not 27 and 23.
- Section 3.2: once `chrono_order` is used, the Sparkov multi-relation and hybrid topologies are no longer those of Amiri and Jaf (2026a). The text must say that they were corrected, as it already does for the IBM card key.

---

## 2. The corrections

All three are switched on with `--corrections all`. Each can also be switched on alone, so that
a change in the results can be attributed to one correction (Section 5.3).

### 2.1 `chrono_order` (fixes B1)

**What changes.** On Sparkov the corrected loader keeps the real transaction time as
`event_time` (seconds, from `trans_date_trans_time`), and the configuration sets
`SORT_KEY_COLS = {"event_time": 1}`. IBM already orders by `Year, Month, Day, hour, minute`, so
nothing changes there.

**What does not change.** Within one card, card-then-time order and real-time order are the
same. The intra-group graph and the LSTM sequences are therefore unchanged; the test checks
both. The construction parameters (relations, k, group-size caps, global k = 2) are unchanged.

**Expected impact.** On Sparkov, only the multi-relation and hybrid graphs change: their
merchant, category and ZIP chains and their global edges now link transactions that are
adjacent in time. The GATv2 baseline and both hybrids can change on these two strategies, and
the mean node degree (Table A1) must be measured again. Intra-group results and the LSTM-only
model are not affected by this correction alone. The direction of the change is not known in
advance.

### 2.2 `causal_features` (fixes B2 and B3)

**What changes.** The per-account amount features are computed for each row from the same
account's **earlier** transactions only, as new columns:

| Dataset | Original column(s) | Corrected column(s) | Definition |
|---|---|---|---|
| Sparkov | `amt_to_avg` | `amt_to_avg_c` | amount / mean amount of the card's earlier transactions; a card's first transaction gets 1 |
| IBM | `user_avg_amount`, `amount_over_user_avg`, `amount_minus_user_avg` | `user_avg_amount_c`, `amount_over_user_avg_c`, `amount_minus_user_avg_c` | mean amount of the user's earlier transactions; the ratio and the difference as before (a zero mean becomes 1, as in the original); a user's first transaction uses its own amount, giving a ratio of 1 and a difference of 0 |

The configuration replaces the original names in `NUMERICAL_COLS` or `DENSE_FEATURE_COLS`, so
the number of model inputs and the architectures are unchanged. Scaling and encoding are still
fitted on each training fold. The original columns are still created by the unchanged model
code, but the model no longer reads them.

**Why causal rather than "fitted on the training fold".** With a split by account, a statistic
fitted on training accounts cannot exist for test accounts; that is exactly bug B3. A row-level
history feature is computed in the same way for every row, needs no fitted statistic, and uses
no information that would not be available when the transaction is scored.

**Expected impact.** All four architectures receive different inputs. On IBM the three features
become informative at test time for the first time, so IBM results may change noticeably, in
either direction. On Sparkov the look-ahead is removed. Any advantage the models drew from a
card's future spending disappears.

### 2.3 `presample_features` (fixes B4)

**What changes.** The history features are computed on the full dataset **before** non-fraud
down-sampling, and then carried onto the retained rows. These are Sparkov `trans_time_diff_c`
and `amt_to_avg_c`, and the IBM user-amount columns. Down-sampling itself (which rows are kept,
and their order) is unchanged; the test checks this row for row.

- **Sparkov:** `trans_time_diff_c` is the time since the card's previous transaction in the
  full data.
- **IBM:** the loader reads the user, date, time and amount of every row of the input file. It
  recomputes which rows the original loader keeps, and stops with an error if the result does
  not match the loaded rows exactly. **The IBM input file must contain all transactions**
  (24.4M). The loader prints `Loaded: N transactions`; check that N is 24,386,900. Reading six
  columns of every row needs a high-RAM runtime. The memory use has not been measured on the
  real file.

**Expected impact.** This removes the "short gap after a fraud" artefact. A fraud that follows
a fraud on the same card is no longer separated from it by a gap that only exists because the
legitimate transactions in between were dropped. Detection of within-burst fraud (Tables 5–6)
is the result most likely to change, and with it the size of the hybrids' advantage. Whether
the advantage remains is the question these runs answer.

### 2.4 Combined effect and what stays fixed

With `--corrections all`, the following are identical to the original runs: the down-sampled
rows, the 80/20 holdout, the five folds, the test set (a prerequisite for the paired
comparison with the original runs), the IBM user–card key, GATv2Conv, early stopping in every
fold, the Parallel fusion fix, all architectures, hyperparameters, the training protocol, the
threshold rule, the metrics and the bootstrap. Only the three feature columns and the Sparkov
time order differ.

---

## 3. Files changed

| File | Change |
|---|---|
| `corrections/common.py` (new) | Correction names and descriptions; `prior_mean` (mean of the earlier rows of the same key, no look-ahead) |
| `corrections/sparkov.py` (new) | Corrected Sparkov loader (follows the original line by line and adds `event_time`, `trans_time_diff_c`, `amt_to_avg_c`); `apply_to_config` |
| `corrections/ibm.py` (new) | Corrected IBM loader (rows from the existing low-memory loader; adds the three `_c` columns, from the full file when `presample_features` is on, with a row-match check); `apply_to_config` |
| `run_fixed.py` | `--corrections none|all|<list>`; corrected loaders and configuration; output to `outcomes_corrected/` (quick runs: `outcomes_corrected_quick/`, ablations: `outcomes_ablation_corrected/<ablation>`); refuses any output folder whose name lacks `corrected`; records the corrections in `run_settings.json` |
| `analysis/make_tables.py`, `analysis/make_figures.py` | `--variant corrected` reads `outcomes_corrected`, `outcomes_ablation_corrected`, `outcomes_cost_corrected` and writes `paper_tables_corrected/`, `paper_figures_corrected/`; the default is unchanged |
| `analysis/burst_stratification.py`, `analysis/rebuild_runs.py` | `--root` (default `outcomes_fixed`, unchanged) |
| `tests/test_corrections.py` (new) | Checks described below |
| `notebooks/corrected_runs.ipynb` (new) | Colab notebook for the corrected experiments |
| `CORRECTIONS.md` (new), `README.md` | This record; a pointer to it |

Not changed: `ibm/` and `sparkov/` (`config.py`, `utils.py`, `gatv2_model.py`, `fixes.py`, the
hybrid model files), `lstm_solo/`, `ablations.py`, `notebooks/paper_reproduction.ipynb`, and
all result folders.

---

## 4. Tests and validation checks

```bash
python tests/test_corrections.py           # about 15 s on a CPU
python tests/test_corrections.py --smoke   # adds end-to-end quick runs of run_fixed.py, about 1 min
python tests/test_ablations.py             # existing ablation checks, still pass
```

The checks use synthetic Sparkov CSV files and an IBM parquet file with the real column layout.

| Check | What it proves |
|---|---|
| `prior_mean` vs brute force; changing later values leaves earlier rows unchanged | The history helper is correct and uses no future rows |
| Sparkov and IBM, no correction | The corrected loaders return exactly the original data frame (`assert_frame_equal`), so the original path is untouched |
| Sparkov, all corrections | Same rows, order and original columns as the original loader. `trans_time_diff_c` and `amt_to_avg_c` equal a brute-force computation on the full card history using earlier transactions only. The original columns differ from them (the bugs are real on this data) |
| Sparkov, `causal_features` only | The amount ratio uses the earlier down-sampled rows; the time gap is unchanged |
| Sparkov, `chrono_order` | The multi-relation edges equal a reference built in real-time order. The original edges equal one built in card order and differ from it (B1 is real). Intra-group edges and LSTM sequences are identical to the original, and sequences are strictly increasing in time |
| IBM, all corrections | Same rows and original columns. The user average equals the mean of the user's earlier transactions in the full file |
| IBM, train and evaluation consistency | The original user average is a single constant on all test users (B3 shown). The corrected one varies by row and is the same whichever split the user falls in |
| Configurations | The models read the `_c` columns, the number of inputs is unchanged, and the original configuration classes are untouched |
| `run_fixed.py` guards | Corrected runs cannot write into `outcomes_fixed`, `outcomes_cost` or any folder without `corrected` in its name. Unknown correction names and the account model are refused |
| `--smoke` | `run_fixed.py --corrections all --quick` trains and evaluates all four models on both datasets |

---

## 5. Running the corrected experiments

Open **`notebooks/corrected_runs.ipynb`** in Colab (A100 recommended, high-RAM for IBM). It
checks out this branch, keeps the new result folders on Google Drive next to the original
ones, runs the tests, and then runs the sections below. From a terminal, the same steps are:

### 5.1 Main runs (Tables 1–4 equivalents)

```bash
git checkout claude/project-thread-ql4xb2
python tests/test_corrections.py
python run_fixed.py --dataset sparkov --data /path/to/sparkov_folder --corrections all --seeds 42
python run_fixed.py --dataset ibm --data /path/to/full_ibm.parquet --corrections all --seeds 42
python analysis/cluster_bootstrap.py --dataset sparkov --outdir outcomes_corrected/sparkov
python analysis/cluster_bootstrap.py --dataset ibm --outdir outcomes_corrected/ibm
```

Results: `outcomes_corrected/<dataset>/runs.csv`, `predictions/`, `cluster_ci.csv`,
`cluster_paired.csv`, `run_settings.json` (lists the corrections).

### 5.2 Corrected against original, on the same test set

The corrected runs use the same test transactions as the original runs, so they can be compared
model by model with the paired cardholder-level cluster bootstrap. The original runs must be
in `outcomes_fixed/`.

```bash
python analysis/compare_variants.py --dataset sparkov --variant-dir outcomes_corrected --ref-dir outcomes_fixed
python analysis/compare_variants.py --dataset ibm --variant-dir outcomes_corrected --ref-dir outcomes_fixed
```

This writes `outcomes_corrected/<dataset>/variant_vs_main.csv`. Its `vs_main_same_model_*`
columns give F1(corrected) − F1(original) for each model and strategy, with a 95 per cent
interval. The corrected hybrid-vs-baseline differences (the new Table 4) are in
`outcomes_corrected/<dataset>/cluster_paired.csv`.

### 5.3 Attributing the change to each correction (recommended)

Each correction alone, for example on the GATv2 baseline and the Sequential model:

```bash
for c in chrono_order causal_features presample_features; do
  python run_fixed.py --dataset sparkov --data /path/to/sparkov_folder --models baseline,seq \
      --corrections $c --seeds 42 --outdir outcomes_corrected_only_$c
  python analysis/compare_variants.py --dataset sparkov --variant-dir outcomes_corrected_only_$c --ref-dir outcomes_fixed
done
```

Repeat with `--dataset ibm` for `causal_features` and `presample_features`; `chrono_order` does
not change IBM.

### 5.4 Burst stratification, ablations, cost, tables and figures

```bash
for d in sparkov ibm; do
  python analysis/burst_stratification.py --dataset $d --window-hours 72 --cluster cardholder --root outcomes_corrected
  python analysis/burst_stratification.py --dataset $d --window-hours 24 --cluster cardholder --root outcomes_corrected
done

# ablations -> outcomes_ablation_corrected/<ablation>/<dataset>
python run_fixed.py --dataset sparkov --data /path/to/sparkov_folder --models seq,par,lstm_only --seeds 42 --corrections all --ablation shuffled_history
python run_fixed.py --dataset sparkov --data /path/to/sparkov_folder --models seq --seeds 42 --corrections all --ablation mlp_encoder
python run_fixed.py --dataset sparkov --data /path/to/sparkov_folder --models par --seeds 42 --corrections all --ablation concat_fusion
for a in shuffled_history mlp_encoder concat_fusion; do
  python analysis/compare_variants.py --dataset sparkov --variant-dir outcomes_ablation_corrected/$a --ref-dir outcomes_corrected
done
# (the same three runs and comparisons with --dataset ibm --data /path/to/full_ibm.parquet)

# cost and graph statistics -> outcomes_cost_corrected
python run_fixed.py --dataset sparkov --data /path/to/sparkov_folder --models baseline --seeds 42 --corrections all --graph-stats --outdir outcomes_cost_corrected
python run_fixed.py --dataset sparkov --data /path/to/sparkov_folder --models seq,par,lstm_only --strategies multi_relation --seeds 42 --corrections all --outdir outcomes_cost_corrected
# (the same two runs with --dataset ibm)

python analysis/make_tables.py --variant corrected    # -> paper_tables_corrected/
python analysis/make_figures.py --variant corrected   # -> paper_figures_corrected/
```

Add `--resume` to any `run_fixed.py` command to skip runs that already finished.

### 5.5 What to send back for validation

`outcomes_corrected/<dataset>/` (`runs.csv`, `cluster_ci.csv`, `cluster_paired.csv`,
`variant_vs_main.csv`, `burst_*`, `run_settings.json`, `graph_stats.csv` if made),
`outcomes_corrected_only_*/`, `outcomes_ablation_corrected/`, `outcomes_cost_corrected/`,
`paper_tables_corrected/`, and the console log of the IBM run (row count and the
pre-sampling check).

---

## 6. Decisions pending (author approval)

*Update:* L1 (full histories), L2 (natural prevalence) and L3 (temporal holdout) are now
implemented as a separate, enhanced protocol: see [`TEMPORAL_PROTOCOL.md`](TEMPORAL_PROTOCOL.md)
and `run_temporal.py`. The `--corrections` runs described above are unchanged. The original
list follows.


1. **L1, context from the full history.** The LSTM sequences (and optionally the graphs) would
   be built from every transaction of a card, with predictions and losses still computed only
   on the sampled rows. This is the change most likely to settle whether the within-burst gain
   is real, but it is a new methodology and is much more expensive on IBM.
2. **L2, natural-prevalence evaluation.** Report precision, F1 and AP on a test set with the
   original fraud rate, or re-weighted to it, alongside the current numbers.
3. **L3, temporal holdout** as an additional robustness experiment.
4. **L5, calendar features.** Re-run without `Year`, `Month` and `Day` on IBM as a sensitivity
   check.
