"""
models.py: the five architectures of the revised protocol, built from the
existing model classes with the same hyperparameters as the original runs.

  baseline   GATv2 (ibm/gatv2_model.py patched to GATv2Conv; sparkov/gatv2_model.py)
  seq        Sequential LSTM->GAT  (lstm_gat_sequential_model.py)
  par        Parallel LSTM||GAT    (lstm_gat_parallel_model.py)
  lstm_only  LSTM-only             (lstm_solo/<dataset>/lstm_only_model.py)
  mlp        MLP, no graph and no history. The class is copied unchanged from
             mlp_baseline.py of Amiri and Jaf (2026a) (repository
             gnn-fraud-topology-isolation), so that repository is not imported or modified.

The model classes are used unchanged; only their LSTM helper is switched to the
vectorised window runner for the window groups built in batching.py.
"""
import importlib

import torch
import torch.nn as nn

from temporal.batching import patch_lstm_runner

KINDS = {  # name: (uses graph, uses LSTM history)
    "baseline": (True, False), "seq": (True, True), "par": (True, True),
    "lstm_only": (False, True), "mlp": (False, False)}
MODULES = {"baseline": "gatv2_model", "seq": "lstm_gat_sequential_model",
           "par": "lstm_gat_parallel_model", "lstm_only": "lstm_only_model"}


# ---- MLP classes, copied from gnn-fraud-topology-isolation/{ibm,sparkov}/mlp_baseline.py ----
class MLPFraudModelIBM(nn.Module):
    """Feature-identical MLP — no graph. edge_index accepted but ignored."""

    def __init__(self, dense_in_dim, high_card_cols, low_card_cols,
                 factor_cardinalities, hidden_dims=None,
                 dropout=0.30, high_card_emb_dim=8, low_card_emb_dim=4):
        super().__init__()
        self.dropout = dropout
        self.high_card_cols = list(high_card_cols)
        self.low_card_cols = list(low_card_cols)
        self.high_emb = nn.ModuleDict({
            col: nn.Embedding(int(factor_cardinalities[col]) + 2, high_card_emb_dim)
            for col in high_card_cols})
        self.low_emb = nn.ModuleDict({
            col: nn.Embedding(int(factor_cardinalities[col]) + 2, low_card_emb_dim)
            for col in low_card_cols})
        if hidden_dims is None: hidden_dims = [256, 128]
        in_dim = (dense_in_dim + len(high_card_cols)*high_card_emb_dim
                  + len(low_card_cols)*low_card_emb_dim)
        layers, prev = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LeakyReLU(), nn.Dropout(dropout)]; prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def encode(self, x_dense, x_high, x_low):
        parts = [x_dense]
        if self.high_card_cols:
            parts.append(torch.cat([self.high_emb[col](x_high[:, i]+1)
                                    for i, col in enumerate(self.high_card_cols)], dim=1))
        if self.low_card_cols:
            parts.append(torch.cat([self.low_emb[col](x_low[:, i]+1)
                                    for i, col in enumerate(self.low_card_cols)], dim=1))
        return torch.cat(parts, dim=1)

    def forward(self, x_dense, x_high, x_low, edge_index=None):
        return self.net(self.encode(x_dense, x_high, x_low)).view(-1)


class MLPFraudModelSparkov(nn.Module):
    """Pure MLP baseline — identical feature encoding to the GNN models, no graph."""

    def __init__(self, cardinalities, cat_cols, num_input_dim,
                 embedding_dim=8, hidden_dims=None, dropout=0.30):
        super().__init__()
        self.cat_cols = list(cat_cols)
        self.dropout = dropout
        if hidden_dims is None: hidden_dims = [256, 128]
        self.embeddings = nn.ModuleDict({
            col: nn.Embedding(cardinalities[col] + 1, embedding_dim)
            for col in cat_cols})
        in_dim = len(cat_cols) * embedding_dim + num_input_dim
        layers, prev = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LeakyReLU(), nn.Dropout(dropout)]; prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_cat_dict, x_num, edge_index=None):
        cat_embs = [self.embeddings[col](x_cat_dict[col]) for col in self.cat_cols]
        x = torch.cat([torch.cat(cat_embs, dim=1), x_num], dim=1)
        return self.net(x).view(-1)


def build_model(name, dataset, info, cfg):
    if name == "mlp":
        if dataset == "ibm":
            return MLPFraudModelIBM(len(info["dense_cols"]), info["high_card_cols"], info["low_card_cols"],
                                    info["factor_cardinalities"], hidden_dims=cfg.MLP_HIDDEN_DIMS,
                                    dropout=cfg.DROPOUT, high_card_emb_dim=cfg.HIGH_CARD_EMB_DIM,
                                    low_card_emb_dim=cfg.LOW_CARD_EMB_DIM)
        return MLPFraudModelSparkov(info["cardinalities"], info["cat_cols"], len(info["num_cols"]),
                                    embedding_dim=cfg.EMBEDDING_DIM, hidden_dims=cfg.MLP_HIDDEN_DIMS,
                                    dropout=cfg.DROPOUT)
    mod = importlib.import_module(MODULES[name])
    if KINDS[name][1]:
        patch_lstm_runner(mod)
    if dataset == "ibm":
        if name == "baseline":
            importlib.import_module("fixes").patch_gatv2_module(mod, use_gatv2conv=True, fix_early_stop=True)
        cls = {"baseline": "GATFraudModel", "seq": "LSTMGATFraudModel",
               "par": "LSTMGATParallelFraudModel", "lstm_only": "LSTMOnlyFraudModel"}[name]
        return getattr(mod, cls)(
            dense_in_dim=len(info["dense_cols"]), high_card_cols=info["high_card_cols"],
            low_card_cols=info["low_card_cols"], factor_cardinalities=info["factor_cardinalities"],
            hidden=cfg.HIDDEN_DIM, heads=cfg.HEADS, dropout=cfg.DROPOUT,
            high_card_emb_dim=cfg.HIGH_CARD_EMB_DIM, low_card_emb_dim=cfg.LOW_CARD_EMB_DIM)
    cls = {"baseline": "GATv2FraudModel", "seq": "LSTMGATSeqFraudModel",
           "par": "LSTMGATParFraudModel", "lstm_only": "LSTMOnlyFraudModel"}[name]
    return getattr(mod, cls)(
        cardinalities=info["cardinalities"], cat_cols=info["cat_cols"], num_input_dim=len(info["num_cols"]),
        embedding_dim=cfg.EMBEDDING_DIM, hidden=cfg.HIDDEN_DIM, heads=cfg.HEADS, dropout=cfg.DROPOUT)


class FeatureStore:
    """All node features on the device; gathers the rows of a batch."""

    def __init__(self, features, device):
        t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
        self.kind, self.info = features.kind, features.info
        if features.kind == "sparkov":
            self.cat, self.num = t(features.cat, torch.long), t(features.num, torch.float32)
        else:
            self.dense = t(features.dense, torch.float32)
            self.high, self.low = t(features.high, torch.long), t(features.low, torch.long)

    def forward(self, model, name, rows, edge_index, groups):
        use_graph, use_lstm = KINDS[name]
        if self.kind == "sparkov":
            x = ({c: self.cat[rows, i] for i, c in enumerate(self.info["cat_cols"])}, self.num[rows])
        else:
            x = (self.dense[rows], self.high[rows], self.low[rows])
        extra = ([edge_index] if use_graph else []) + ([groups] if use_lstm else [])
        return model(*x, *extra)
