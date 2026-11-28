"""
fixes.py — Sparkov counterpart of ibm/fixes.py.

Sparkov needs fewer corrections: its baseline already uses GATv2Conv, its
early stopping works in every fold, and `cc_num` is a real card number, so
issues 3, 4 and 10 do not apply. The only change here is a separate output
directory, so corrected runs never overwrite ../outcomes.
(The parallel-fusion fix, H1, is in lstm_gat_parallel_model.py itself.)
"""
from config import CardFraudConfig


class CardFraudConfigFixed(CardFraudConfig):
    OUTCOME_DIR = "../outcomes_fixed"
