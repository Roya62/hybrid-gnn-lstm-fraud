# Directed money-flow graphs for anti-money laundering

A follow-up study, separate from the paper in the repository root. It asks whether a graph
neural network on the **directed graph of transfers between accounts** can capture
suspicious multi-hop relationships, such as

```
Account A → Account B → Account C → Account D
```

that are not visible in a transaction's own features or in similarity between accounts,
and whether the model **learns** when such relationships matter, instead of treating every
account connected to laundering as suspicious.

Data: **IBM Transactions for Anti-Money Laundering (AMLworld)**, synthetic bank transfers
with sender, receiver, amount, currency, payment format and time, laundering labels and,
for most laundering transactions, the typology they belong to (fan-out, fan-in, cycle,
stack, bipartite, scatter–gather, gather–scatter, random). The study uses `HI-Small`
(higher illicit ratio) and `LI-Small` (lower illicit ratio).

## Research questions

| | Question | How it is tested |
|---|---|---|
| **RQ1** | Does the directed money-flow graph help, and is it the **direction** and the **actual sender–receiver pairing** that help? | The same GNN on six graph variants (below), compared with paired cluster-bootstrap intervals |
| **RQ2** | Does deeper message passing (more hops) help, mainly on **multi-hop typologies**? | 1–4 layers; recall on hub typologies (fan-in, fan-out) versus multi-hop typologies (cycle, stack, bipartite, scatter–gather, gather–scatter) |
| **RQ3** | Is there multi-hop signal at all, and does the GNN learn **more than "connected to a known launderer"**? | Exposure analysis before modelling; a guilt-by-association baseline that uses the same information without learning |

## Design

**Graph.** Accounts (bank and account number) are nodes; every transaction is a directed
edge sender → receiver carrying its features (amounts, currencies, payment format, time).
Node inputs are only in- and out-degree. **No label is ever a model input.**

**Graph variants (RQ1).** One architecture, one training protocol; only the graph changes.

| Variant | Messages | What it isolates |
|---|---|---|
| `none` | no graph (MLP on the transaction alone) | value of any account context |
| `undirected` | both directions, one shared message function | value of connectivity without direction |
| `incoming` | along the money flow only (an account hears from its senders) | upstream information |
| `outgoing` | against the money flow only (an account hears from its receivers) | downstream information |
| `directed` | separate incoming and outgoing message functions, combined per account | value of direction |
| `shuffled` | `directed` model on a degree-preserving rewired graph | value of the **actual pairing**: receivers are permuted within each day, so every account keeps its daily in- and out-degree and every edge keeps its features and time |

`directed` and `shuffled` have identical parameters, so their comparison is free of any
capacity difference. `undirected`, `incoming` and `outgoing` are also parameter-matched to
each other; `directed` has more parameters than these because it has two message functions,
which is reported in the cost table.

**Scoring.** A transaction u → v is scored from the embeddings of u and v and its own
features: `MLP([h_u, h_v, edge(u→v)])`. With L message-passing layers, h_u summarises flows
up to L hops from u. The default operator is GINE (it uses edge features in its messages);
GATv2 is available (`GNN_OPERATOR = "gatv2"`).

**Protocol (identical for every model).**
- Transactions sorted by time; first 60 per cent train, next 20 per cent validation, last 20 per cent test.
- Information rule: a transaction on day d is scored with the edges up to the end of day d and none after.
- Encoders and scalers are fitted on training rows; only training labels are used for learning.
- Early stopping on validation PR-AUC; the decision threshold maximises validation F1 and is then fixed for the test set.

**Exposure analysis (RQ3, before modelling).** Accounts in a laundering transaction of the
training period are the seeds. For every other account active in the test period, its hop
distance to the seeds is measured on the training-period graph: downstream (money from a
seed reached it), upstream (its money reached a seed) and undirected. The table gives the
share of accounts at each distance that take part in test-period laundering, and its lift
over the base rate. A lift near 1 beyond one hop would mean deeper models have little to gain.

**Guilt-by-association baseline (RQ3).** Scores each transaction by how close its sender or
receiver is to a seed account, on the graph up to the end of its day, with no learning.
If the GNN does no better than this, it has learnt nothing beyond proximity.

**Statistics.** Transactions of the same sender are not independent, so intervals come from a
paired cluster bootstrap over sender accounts (1,000 resamples), with the thresholds fixed
on validation.

## Outputs

| File | Content |
|---|---|
| `table1_datasets.csv` | dataset, split and graph statistics |
| `table2_variants.csv` | F1, precision, recall, PR-AUC per graph variant (RQ1) |
| `table3_typology_<dataset>.csv` | recall by typology and for hub versus multi-hop typologies |
| `table4_depth.csv` | depth 1–4 for the directed and undirected graphs (RQ2) |
| `table5_exposure_<dataset>.csv` | laundering rate and lift by hop distance (RQ3) |
| `table6_bootstrap_<dataset>.csv` | paired F1 differences with 95 per cent intervals |
| `table7_cost.csv` | parameters, training time, peak GPU memory |
| `fig1_exposure_*.png`, `fig2_typology_*.png`, `fig3_depth.png` | figures |
| `RESULTS.md` | everything in one file |

## Running

In Colab: open [`money_flow_colab.ipynb`](money_flow_colab.ipynb) (A100, High-RAM) and run
all cells. From a terminal:

```bash
pip install torch torch_geometric pandas scikit-learn scipy matplotlib tabulate
python tests/test_graphs.py                                   # checks of the graph variants
python experiments.py --data_dir <folder with the Kaggle files> --out_dir <output folder>
python experiments.py ... --quick                             # 2 epochs: checks everything runs
```

Each finished run is saved in `<out_dir>/<dataset>/preds/` and skipped next time, so after
a disconnect run the same command again. If the GPU runs out of memory, set
`GRAPH_WINDOW_DAYS = 3` or `GNN_HIDDEN = 32` in `config.py` and report the change.

## Files

| File | Content |
|---|---|
| `config.py` | every setting |
| `data.py` | loading, typology matching, chronological split, features (same as the earlier AML typology study) |
| `graphs.py` | money-flow graph, message directions per variant, degree-preserving shuffle, graph statistics |
| `models.py` | MLP and the money-flow GNN |
| `train.py` | training and inference |
| `association.py` | exposure analysis and guilt-by-association baseline |
| `evaluate.py` | metrics, typology recall, paired cluster bootstrap |
| `experiments.py` | runs everything and writes all tables and figures |
| `tests/` | unit checks and a small synthetic dataset in the AML file format |

## Data source

Altman, E., Blanuša, J., von Niederhäusern, L., Egressy, B., Anghel, A. and Atasu, K. (2023).
Realistic synthetic financial transactions for anti-money laundering models. *Advances in
Neural Information Processing Systems 36* (Datasets and Benchmarks Track), pp. 29851–74.
Kaggle: <https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml>
