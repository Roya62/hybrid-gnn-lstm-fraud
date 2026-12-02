"""train.py: training and inference for the MLP and the money-flow GNNs.

Information rule (the same for every model): a transaction on day d is scored using
all transactions up to the end of day d and none after.
  MLP : the transaction alone.
  GNN : the graph holds every edge up to the end of day d (or the last
        GRAPH_WINDOW_DAYS days); one full-graph pass per day.
Only training labels are used for learning. Early stopping uses validation PR-AUC,
and the decision threshold maximises validation F1 and is then fixed for testing.
"""
import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_curve

from graphs import shuffled_receivers
from models import FlowGNN, MLPModel


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def get_device(cfg):
    return torch.device("cuda" if (cfg.DEVICE == "cuda" and torch.cuda.is_available()) else "cpu")


def pr_auc(y, p):
    return float(average_precision_score(y, p)) if y.sum() > 0 else float("nan")


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    if not len(thr):
        return 0.5
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[int(np.nanargmax(f1[:-1]))])


def pos_weight(y, cfg, device):
    pos = max(1.0, float(y.sum())); neg = max(1.0, float(len(y) - y.sum()))
    return torch.tensor([min(neg / pos, cfg.POS_WEIGHT_CAP)], device=device)


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


# =============================================================================
#  MLP (no graph)
# =============================================================================
@torch.no_grad()
def _predict_mlp(model, rows, T, bs):
    model.eval()
    out = [torch.sigmoid(model(T["Xn"][rows[i:i + bs]], T["Xc"][rows[i:i + bs]])).float().cpu()
           for i in range(0, len(rows), bs)]
    return torch.cat(out).numpy() if out else np.zeros(0)


def train_mlp(B, cfg, seed=0, verbose=True):
    set_seed(seed); dev = get_device(cfg)
    T = {k: torch.tensor(B[k], device=dev) for k in ("Xn", "Xc", "y")}
    rows = {s: torch.tensor(np.where(B["split"] == s)[0], device=dev) for s in (0, 1, 2)}
    model = MLPModel(B["Xn"].shape[1], B["cardinalities"], cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight(B["y"][B["split"] == 0], cfg, dev))
    y_va = B["y"][B["split"] == 1]
    best, best_state, bad, t_start = -1, None, 0, time.time()
    for ep in range(1, cfg.MAX_EPOCHS + 1):
        model.train()
        perm = rows[0][torch.randperm(len(rows[0]), device=dev)]
        for i in range(0, len(perm), cfg.BATCH_SIZE):
            idx = perm[i:i + cfg.BATCH_SIZE]
            loss = lossf(model(T["Xn"][idx], T["Xc"][idx]), T["y"][idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        ap = pr_auc(y_va, _predict_mlp(model, rows[1], T, 4 * cfg.BATCH_SIZE))
        if verbose:
            print(f"    [none (MLP) seed {seed}] epoch {ep:2d}  val PR-AUC {ap:.4f}")
        if ap > best + 1e-5:
            best, best_state, bad = ap, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.PATIENCE:
                break
    model.load_state_dict(best_state)
    info = {"n_params": count_params(model), "train_minutes": (time.time() - t_start) / 60}
    return (_predict_mlp(model, rows[1], T, 4 * cfg.BATCH_SIZE),
            _predict_mlp(model, rows[2], T, 4 * cfg.BATCH_SIZE), info)


# =============================================================================
#  GNN on the money-flow graph
# =============================================================================
class DayGraphs:
    """Edges up to the end of each day; for the 'shuffled' variant the message-passing
    receivers are rewired (scored transactions keep their real sender and receiver)."""
    def __init__(self, B, cfg, device, shuffle_seed=None):
        self.dev = device
        self.src = torch.tensor(B["src"], device=device)
        self.dst = torch.tensor(B["dst"], device=device)
        mp_dst = B["dst"] if shuffle_seed is None else shuffled_receivers(B["dst"], B["day"], shuffle_seed)
        self.mp_dst = torch.tensor(mp_dst, device=device)
        self.Xn = torch.tensor(B["Xn"], device=device); self.Xc = torch.tensor(B["Xc"], device=device)
        self.y = torch.tensor(B["y"], device=device)
        self.n_nodes = B["n_nodes"]
        t = B["t_min"]
        self.days = {}
        for d in np.unique(B["day"]):
            end = B["day_end_min"][d]
            hi = int(np.searchsorted(t, end, "right"))
            lo = 0 if cfg.GRAPH_WINDOW_DAYS is None else int(np.searchsorted(t, end - cfg.GRAPH_WINDOW_DAYS * 1440, "right"))
            rows_d = np.where(B["day"] == d)[0]
            self.days[int(d)] = {"lo": lo, "hi": hi, "rows": {
                s: torch.tensor(rows_d[B["split"][rows_d] == s], device=device) for s in (0, 1, 2)}}

    def days_with(self, s):
        return [d for d, v in self.days.items() if len(v["rows"][s])]

    def embed(self, model, d):
        g = self.days[d]; sl = slice(g["lo"], g["hi"])
        return model.node_embeddings(self.n_nodes, self.src[sl], self.mp_dst[sl], self.Xn[sl], self.Xc[sl])

    def score(self, model, h, rows):
        return model.score(h, self.src[rows], self.dst[rows], self.Xn[rows], self.Xc[rows])


@torch.no_grad()
def _predict_gnn(model, G, s):
    model.eval(); probs, order = [], []
    for d in G.days_with(s):
        rows = G.days[d]["rows"][s]
        probs.append(torch.sigmoid(G.score(model, G.embed(model, d), rows)).float().cpu()); order.append(rows.cpu())
    probs, order = torch.cat(probs).numpy(), torch.cat(order).numpy()
    return probs[np.argsort(order)]


def train_gnn(B, cfg, variant="directed", layers=None, seed=0, graphs=None, verbose=True):
    set_seed(seed); dev = get_device(cfg); layers = layers or cfg.GNN_LAYERS
    G = graphs or DayGraphs(B, cfg, dev, shuffle_seed=seed if variant == "shuffled" else None)
    model = FlowGNN(B["Xn"].shape[1], B["cardinalities"], cfg, variant, layers).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight(B["y"][B["split"] == 0], cfg, dev))
    y_va = B["y"][B["split"] == 1]
    train_days = G.days_with(0)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best, best_state, bad, t_start = -1, None, 0, time.time()
    for ep in range(1, cfg.GNN_MAX_EPOCHS + 1):
        model.train()
        for d in np.random.permutation(train_days):
            rows = G.days[int(d)]["rows"][0]
            loss = lossf(G.score(model, G.embed(model, int(d)), rows), G.y[rows])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        ap = pr_auc(y_va, _predict_gnn(model, G, 1))
        if verbose:
            print(f"    [{variant} {layers}L seed {seed}] epoch {ep:3d}  val PR-AUC {ap:.4f}")
        if ap > best + 1e-5:
            best, best_state, bad = ap, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.GNN_PATIENCE:
                break
    model.load_state_dict(best_state)
    info = {"n_params": count_params(model), "train_minutes": (time.time() - t_start) / 60,
            "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else float("nan")}
    return _predict_gnn(model, G, 1), _predict_gnn(model, G, 2), G, info
