# Account-level analysis (not part of the paper)

This folder holds the account-level experiment that the paper excludes. Each account's
transactions are aggregated into one node, and the GATv2 model of Amiri and Jaf (2026a) is
trained on an account-to-account graph (strategies `similarity`, `shared_merchant` and
`combined`).

| File | Content |
|---|---|
| `ibm/account_gat_homogeneous_model.py` | Account aggregation and account graph, IBM |
| `sparkov/account_gat_homogeneous_model.py` | The same for Sparkov |
| `account_level_analysis.ipynb` | Runs the model and shows why its F1 is not informative |

## Why it is excluded

Transaction-level down-sampling happens before accounts are aggregated. Fraudulent
transactions are all kept, but some legitimate accounts lose all their transactions and drop
out of the aggregated data. The account-level fraud rate therefore rises to about 73 per cent
on IBM and 98.5 per cent on Sparkov. At these rates even predicting every account as
fraudulent gives a high F1, so F1 says little about the model. The runner reports this
all-fraud baseline and a logistic-regression baseline next to the model, which makes the
effect visible.

A meaningful account-level evaluation needs a sampling scheme that keeps a representative set
of legitimate accounts (for example, sampling accounts rather than transactions). This is
listed as future work in the paper.

## Running it

Open `account_level_analysis.ipynb` in Colab, or from the repository root:

```bash
python run_fixed.py --dataset ibm --data /path/to/reduced_dataset.parquet --models account --seeds 42 --outdir outcomes_account
python run_fixed.py --dataset sparkov --data /path/to/sparkov_folder --models account --seeds 42 --outdir outcomes_account
```

Results: `outcomes_account/<dataset>/runs.csv` and `account_reference_baselines.csv`.
