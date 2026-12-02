"""config.py: every setting of the directed money-flow study.

Change values here, or override attributes of a Config instance in the notebook.
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Config:
    # ---------------- data ----------------
    DATA_DIR: str = "data"                 # folder holding the Kaggle files
    DATASETS: List[str] = field(default_factory=lambda: ["HI-Small", "LI-Small"])
    TRANS_SUFFIX: str = "_Trans.csv"
    PATTERNS_SUFFIX: str = "_Patterns.txt"
    DROP_EXACT_DUPLICATES: bool = False
    OUT_DIR: str = "outputs"

    # ---------------- protocol ----------------
    SPLIT: tuple = (0.6, 0.2, 0.2)         # chronological train / validation / test
    DAY_HOURS: int = 24                    # information cut-off: end of each day
    SEEDS: List[int] = field(default_factory=lambda: [42])

    # ---------------- training ----------------
    LR: float = 1e-3
    WEIGHT_DECAY: float = 1e-5
    POS_WEIGHT_CAP: float = 50.0           # class weight = min(neg/pos, cap)
    DROPOUT: float = 0.1
    CAT_EMB_DIM: int = 4
    HEAD_HIDDEN: int = 128

    # MLP (no graph): mini-batches of transactions
    BATCH_SIZE: int = 4096
    MAX_EPOCHS: int = 30
    PATIENCE: int = 4
    MLP_HIDDEN: List[int] = field(default_factory=lambda: [256, 128])

    # GNN on the money-flow graph: one full-graph step per training day
    GNN_OPERATOR: str = "gine"             # "gine" (default) or "gatv2"
    GNN_HIDDEN: int = 64
    GNN_LAYERS: int = 2                    # message-passing depth = number of hops
    GAT_HEADS: int = 4
    EDGE_DIM: int = 32
    GNN_MAX_EPOCHS: int = 150
    GNN_PATIENCE: int = 15
    GRAPH_WINDOW_DAYS: Optional[int] = None  # None = all edges up to the cut-off

    # ---------------- graph variants (research question 1) ----------------
    # none        no graph (MLP on the transaction alone)
    # undirected  money-flow edges, direction ignored
    # incoming    messages only along the money flow (a node hears from its senders)
    # outgoing    messages only against the money flow (a node hears from its receivers)
    # directed    separate incoming and outgoing message functions (direction-aware)
    # shuffled    directed model on a degree-preserving rewired graph (control)
    VARIANTS: List[str] = field(default_factory=lambda: [
        "none", "undirected", "incoming", "outgoing", "directed", "shuffled"])

    # ---------------- depth (research question 2) ----------------
    DEPTHS: List[int] = field(default_factory=lambda: [1, 2, 3, 4])
    DEPTH_VARIANTS: List[str] = field(default_factory=lambda: ["directed", "undirected"])
    DEPTH_DATASET: str = "HI-Small"

    # ---------------- association analyses (research question 3) ----------------
    HOP_MAX: int = 4                       # hop distances for the exposure analysis
    HEURISTIC_HOPS: List[int] = field(default_factory=lambda: [1, 2])   # guilt-by-association baseline

    # ---------------- statistics ----------------
    N_BOOT: int = 1000                     # paired block bootstrap over test days

    DEVICE: str = "cuda"                   # falls back to cpu if unavailable

    # typology groups
    HUB_TYPOLOGIES: List[str] = field(default_factory=lambda: ["FAN-IN", "FAN-OUT"])
    MULTI_HOP_TYPOLOGIES: List[str] = field(default_factory=lambda: [
        "CYCLE", "STACK", "BIPARTITE", "SCATTER-GATHER", "GATHER-SCATTER"])
    TYPOLOGY_ORDER: List[str] = field(default_factory=lambda: [
        "FAN-OUT", "FAN-IN", "CYCLE", "BIPARTITE", "STACK",
        "SCATTER-GATHER", "GATHER-SCATTER", "RANDOM", "UNATTRIBUTED"])
