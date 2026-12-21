"""
data.py: full-history data, chronological split and train-period preprocessing
for the revised (temporal) protocol.

Nothing is deleted from the data. Every transaction of the dataset is a node
and part of the account histories; only the TRAINING TARGETS are sampled
(temporal/train.py). Validation and test keep the natural fraud prevalence.

Node ids are chronological: after loading, transactions are sorted by real
time (ties: original file/row order) and node i is the i-th transaction in
time. "Earlier" therefore means "smaller node id" everywhere in temporal/.
"""
import importlib
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from corrections.common import parse_corrections


# ---------------------------------------------------------------------------
#  configuration
# ---------------------------------------------------------------------------
TEMPORAL_DEFAULTS = dict(
    TRAIN_FRAC=0.70, VAL_FRAC=0.15,          # test = the rest (0.15)
    MIN_FRAUD_PER_SPLIT=100,                 # refuse a split with fewer frauds in any partition
    TARGET_RATIO=10,                         # legitimate training targets per fraudulent one (1:10)
    RESAMPLE_EACH_EPOCH=True,                # draw new legitimate targets every epoch
    CLASS_WEIGHT="none",                     # none | sqrt | balanced (on top of target sampling)
    SEQ_WINDOW=32,                           # LSTM history: this transaction and its 31 predecessors on the card
    BATCH_SIZE=512,                          # training targets per step (graph and MLP models)
    LSTM_BATCH_SIZE=256,                     # training targets per step (models with an LSTM)
    EVAL_BATCH_SIZE=4096, LSTM_EVAL_BATCH_SIZE=1024,
    T_MAX_EPOCHS=30, T_PATIENCE=5,           # one epoch = one pass over the sampled training targets
    MONITOR_LEGIT_FRACTION=1.0,              # share of legitimate validation rows used for early stopping
    KNN_BLOCK=10_000,                        # chronological block size of the causal k-NN (hybrid strategy)
    USER_FRACTION=1.0,                       # IBM: keep this share of users, with all their transactions
    EXCLUDE_FEATURES=(),                     # model input columns left out (see TEMPORAL_PROTOCOL.md)
)
DATASET_TEMPORAL_DEFAULTS = {
    "sparkov": dict(),
    # Year: under a chronological split every test year is outside the training range
    "ibm": dict(MONITOR_LEGIT_FRACTION=0.05, KNN_BLOCK=50_000, EXCLUDE_FEATURES=("Year",)),
}


def setup_dataset_paths(repo, dataset):
    """Same module search order as run_fixed.setup_paths: the dataset folder first."""
    import sys
    for p in (os.path.join(repo, "lstm_solo", dataset), os.path.join(repo, dataset)):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def make_config(dataset, seed=42, **overrides):
    """The corrected dataset configuration (user-card key on IBM, GATv2Conv, corrected
    history features and real-time order) plus the temporal settings."""
    fixes = importlib.import_module("fixes")
    corr = importlib.import_module(f"corrections.{dataset}")
    cfg = fixes.IBMFraudConfigFixed() if dataset == "ibm" else fixes.CardFraudConfigFixed()
    corr.apply_to_config(cfg, parse_corrections("all"))
    for k, v in {**TEMPORAL_DEFAULTS, **DATASET_TEMPORAL_DEFAULTS[dataset]}.items():
        setattr(cfg, k, v)
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    excl = set(cfg.EXCLUDE_FEATURES or ())
    for attr in ("NUMERICAL_COLS", "CATEGORICAL_COLS", "DENSE_FEATURE_COLS", "HIGH_CARD_COLS", "LOW_CARD_COLS"):
        if hasattr(cfg, attr):
            setattr(cfg, attr, [c for c in getattr(cfg, attr) if c not in excl])
    cfg.SEED = seed
    cfg.DATASET = dataset
    return cfg


# ---------------------------------------------------------------------------
#  loading (no down-sampling)
# ---------------------------------------------------------------------------
def load_frame(dataset, path, cfg):
    """All transactions with the corrected history features, in chronological order.

    Adds: `t` (seconds), `card` (account key of LSTM sequences and intra-group
    edges), `user` (cluster key), `y` (label), `orig_row` (row before sorting)."""
    corr = importlib.import_module(f"corrections.{dataset}")
    if dataset == "sparkov":
        dcfg = importlib.import_module("config").CardFraudConfig()
        dcfg.DOWNSAMPLE_NONFRAUD = 0                 # keep every transaction
        df = corr.load_and_preprocess_corrected(os.path.join(path, "fraudTrain.csv"),
                                                os.path.join(path, "fraudTest.csv"),
                                                dcfg, parse_corrections("all"))
        df["t"] = df[corr.TIME_COL].astype(np.int64)
        df["card"] = df["cc_num"].astype(np.int64)
        df["user"] = df["card"]
    else:
        fixes = importlib.import_module("fixes")
        dcfg = importlib.import_module("config").IBMFraudConfig()
        dcfg.DOWNSAMPLE = False                      # keep every transaction
        # without down-sampling the loaded rows ARE the full data, so causal_features on
        # them equals causal_features + presample_features
        df = corr.load_and_preprocess_corrected(path, dcfg, ("causal_features",))
        if cfg.USER_FRACTION < 1.0:
            users = np.sort(df["User"].unique())
            keep = np.random.default_rng(cfg.SEED).choice(
                users, size=max(1, int(round(cfg.USER_FRACTION * len(users)))), replace=False)
            df = df[df["User"].isin(set(keep))].reset_index(drop=True)
            print(f"User sample: {len(keep):,} of {len(users):,} users, {len(df):,} transactions "
                  "(complete histories kept)")
        df = fixes.add_card_uid(df)
        df["t"] = ((pd.to_datetime(df["transaction_dt"]) - pd.Timestamp("1970-01-01"))
                   // pd.Timedelta(seconds=1)).astype(np.int64)
        df["card"] = pd.factorize(df["card_uid"])[0].astype(np.int64)
        df["user"] = df["User"].astype(np.int64)
    df["y"] = df[cfg.TARGET_COL].astype(np.int8)
    df["orig_row"] = np.arange(len(df), dtype=np.int64)
    df = df.sort_values(["t", "orig_row"], kind="mergesort").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
#  chronological split
# ---------------------------------------------------------------------------
@dataclass
class Split:
    train_end: int          # node ids [0, train_end) are the training period
    val_end: int            # [train_end, val_end) validation, [val_end, n) test
    n: int
    summary: pd.DataFrame = field(default=None)

    @property
    def train(self): return np.arange(0, self.train_end)

    @property
    def val(self): return np.arange(self.train_end, self.val_end)

    @property
    def test(self): return np.arange(self.val_end, self.n)


def chronological_split(t, y, train_frac, val_frac, min_fraud=0):
    """Cut the time-sorted transactions at the given shares, moved back to the first
    transaction of the cut's timestamp, so that every training transaction is strictly
    earlier than every validation transaction, and validation than test."""
    t = np.asarray(t); y = np.asarray(y)
    n = len(t)
    assert np.all(np.diff(t) >= 0), "transactions must be sorted by time"
    c1 = int(np.searchsorted(t, t[int(np.floor(train_frac * n))], side="left"))
    c2 = int(np.searchsorted(t, t[int(np.floor((train_frac + val_frac) * n))], side="left"))
    if not (0 < c1 < c2 < n):
        raise ValueError(f"degenerate split: cuts at {c1} and {c2} of {n}")
    rows = []
    for name, a, b in (("train", 0, c1), ("val", c1, c2), ("test", c2, n)):
        rows.append({"partition": name, "first_node": a, "last_node": b - 1, "n": b - a,
                     "n_fraud": int(y[a:b].sum()), "fraud_rate": float(y[a:b].mean()),
                     "t_start": pd.Timestamp(int(t[a]), unit="s"), "t_end": pd.Timestamp(int(t[b - 1]), unit="s")})
    summary = pd.DataFrame(rows)
    low = summary[summary.n_fraud < min_fraud]
    if len(low):
        raise ValueError("too few frauds for a reliable evaluation in: "
                         + ", ".join(f"{r.partition} ({r.n_fraud})" for r in low.itertuples())
                         + f"; minimum {min_fraud}. Change --train-frac/--val-frac.")
    return Split(c1, c2, n, summary)


# ---------------------------------------------------------------------------
#  preprocessing fitted on the training period only
# ---------------------------------------------------------------------------
@dataclass
class Features:
    """Model inputs for every node, in node-id order."""
    kind: str                       # "sparkov" or "ibm"
    cat: np.ndarray = None          # sparkov: [N, n_cat] int64 codes (unknown = n_classes)
    num: np.ndarray = None          # sparkov: [N, n_num] float32 standardised
    dense: np.ndarray = None        # ibm: [N, n_dense] float32 standardised
    high: np.ndarray = None         # ibm: [N, n_high] int64 codes (unknown = -1)
    low: np.ndarray = None          # ibm: [N, n_low]  int64 codes (unknown = -1)
    info: dict = None               # cardinalities and column names for the model constructors

    def similarity_matrix(self):
        """Features used for similarity edges, stacked as in the original graph builders."""
        if self.kind == "sparkov":
            return np.hstack([self.cat.astype("float32"), self.num.astype("float32")])
        return np.hstack([self.dense.astype("float32"), self.high.astype("float32"),
                          self.low.astype("float32")])


def _standardise(X_all, train_end):
    X_tr = X_all[:train_end].astype(np.float64)
    mean, std = X_tr.mean(axis=0), X_tr.std(axis=0)
    return mean, std


def fit_transform(df, cfg, train_end):
    """Encoders and scalers fitted on training-period transactions only, applied to all.

    Same semantics as the fold preprocessors of the original code (tested):
      sparkov  LabelEncoder per categorical column (sorted classes, unseen -> n_classes),
               StandardScaler on the numerical columns
      ibm      factor maps in order of appearance (unseen -> -1), mean/std scaling with
               std 0 -> 1, float32 arithmetic as in utils.FoldPreprocessor"""
    tr = df.iloc[:train_end]
    if cfg.DATASET == "sparkov":
        cat = np.empty((len(df), len(cfg.CATEGORICAL_COLS)), dtype=np.int64)
        card = {}
        for i, col in enumerate(cfg.CATEGORICAL_COLS):
            classes = np.unique(tr[col].astype(str).to_numpy())
            codes = pd.Categorical(df[col].astype(str), categories=classes).codes.astype(np.int64)
            codes[codes < 0] = len(classes)
            cat[:, i] = codes; card[col] = len(classes)
        num_cols = [c for c in cfg.NUMERICAL_COLS if c in df.columns]
        X = df[num_cols].to_numpy(dtype=np.float64)
        mean, std = _standardise(X, train_end)
        std = np.where(std == 0, 1.0, std)
        num = ((X - mean) / std).astype(np.float32)
        return Features("sparkov", cat=cat, num=num,
                        info=dict(cardinalities=card, cat_cols=list(cfg.CATEGORICAL_COLS), num_cols=num_cols))
    high_cols = [c for c in cfg.HIGH_CARD_COLS if c in df.columns]
    low_cols = [c for c in cfg.LOW_CARD_COLS if c in df.columns]
    cards, coded = {}, {}
    for col in high_cols + low_cols:
        uniques = pd.Index(tr[col].fillna("UNK").astype(str).unique())
        coded[col] = pd.Categorical(df[col].fillna("UNK").astype(str), categories=uniques).codes.astype(np.int64)
        cards[col] = len(uniques)
    dense_cols = [c for c in cfg.DENSE_FEATURE_COLS if c in df.columns]
    X = df[dense_cols].astype("float32").to_numpy(copy=True)
    mean = X[:train_end].mean(axis=0, dtype=np.float64).astype("float32")
    std = X[:train_end].std(axis=0, dtype=np.float64).astype("float32")
    std[std == 0] = 1.0
    dense = ((X - mean) / std).astype("float32")
    high = np.stack([coded[c] for c in high_cols], 1) if high_cols else np.zeros((len(df), 0), np.int64)
    low = np.stack([coded[c] for c in low_cols], 1) if low_cols else np.zeros((len(df), 0), np.int64)
    return Features("ibm", dense=dense, high=high, low=low,
                    info=dict(dense_cols=dense_cols, high_card_cols=high_cols, low_card_cols=low_cols,
                              factor_cardinalities=cards))


# ---------------------------------------------------------------------------
#  account sequences (for LSTM history windows)
# ---------------------------------------------------------------------------
@dataclass
class Sequences:
    order: np.ndarray       # node ids sorted by (card, time): each card's history is a contiguous block
    pos: np.ndarray         # pos[node] = position of the node in `order`
    start: np.ndarray       # start[node] = position in `order` of the first transaction of its card


def card_sequences(card):
    card = np.asarray(card)
    n = len(card)
    order = np.lexsort((np.arange(n), card))      # node ids are chronological, so this is (card, time)
    pos = np.empty(n, dtype=np.int64); pos[order] = np.arange(n)
    c = card[order]
    new = np.ones(n, dtype=bool); new[1:] = c[1:] != c[:-1]
    block_start = np.maximum.accumulate(np.where(new, np.arange(n), 0))
    start = np.empty(n, dtype=np.int64); start[order] = block_start
    return Sequences(order=order, pos=pos, start=start)
