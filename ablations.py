"""Ablations and cost measurements (Table 7 and Table A2 of the paper); no model file is edited.

Each ablation replaces one function or class inside an already-imported model
module before training starts, so everything else (data, splits, graphs,
features, training loop, thresholding, ensemble) stays exactly as in the main
experiments.

  shuffled_history  LSTM branch (Sequential, Parallel, LSTM-only): every
                    transaction is encoded from its card's EARLIER transactions
                    (same window as the main runs) in a fixed random order,
                    followed by the transaction itself. The target transaction
                    is always last and no later transaction is ever used.
                    With no shuffling this computes exactly the same output as
                    the main runs' causal LSTM (checked in test_ablations.py),
                    so the main results are the 'ordered' condition.
  concat_fusion     Parallel: per-node cross-attention fusion replaced by
                    concatenation of the GAT and LSTM representations followed
                    by one linear layer to the classifier's input width.
  mlp_encoder       Sequential: the LSTM is replaced by a two-layer per-node MLP
                    of the same output width (no temporal ordering at all):
                    'GATv2 with a non-recurrent MLP encoder'.

Measurements (any run): trainable parameters, wall-clock training time,
test-inference time (test-graph construction + 5-model ensemble forward pass),
peak GPU memory; optional per-graph statistics (nodes, edges, mean degree).
"""
import time
import numpy as np
import torch
import torch.nn as tnn

ABLATIONS = ("none", "shuffled_history", "concat_fusion", "mlp_encoder")
ALLOWED = {"shuffled_history": {"seq", "par", "lstm_only"},
           "concat_fusion": {"par"},
           "mlp_encoder": {"seq"}}


# ----------------------------------------------------------------------------- shuffled history
def history_rows(groups, shuffle=True, seed=0):
    """For every node in `groups` (lists of node ids in time order, already
    windowed exactly as in the main runs) build one input sequence:
    [earlier nodes of its window, in random order if shuffle] + [node].
    Returns (idx [M, W] int64, lengths [M], targets [M]) sorted by length desc."""
    rng = np.random.default_rng(seed)
    W = max(len(g) for g in groups)
    idx_parts, len_parts, tgt_parts = [], [], []
    for g in groups:
        g = np.asarray(g, dtype=np.int64)
        L = len(g)
        if shuffle:
            keys = rng.random((L, L))
        else:
            keys = np.tile(np.arange(L, dtype=float), (L, 1))
        keys[np.triu_indices(L)] = np.inf           # position t may use only j < t
        order = np.argsort(keys, axis=1, kind="stable")
        M = g[order]                                  # row t: shuffled history first
        M[np.arange(L), np.arange(L)] = g             # then the target itself at position t
        pad = np.zeros((L, W), dtype=np.int64)
        pad[:, :L] = M
        idx_parts.append(pad)
        len_parts.append(np.arange(1, L + 1))
        tgt_parts.append(g)
    idx = np.concatenate(idx_parts); lengths = np.concatenate(len_parts); tgt = np.concatenate(tgt_parts)
    o = np.argsort(-lengths, kind="stable")
    return idx[o], lengths[o], tgt[o]


def make_history_runner(shuffle=True, seed=0, chunk=16384):
    cache = {}

    def run(lstm, x, groups, device):
        N = x.size(0)
        out = torch.zeros(N, lstm.hidden_size, device=device)
        if not groups:
            return out
        key = id(groups)
        if key not in cache or cache[key][0] is not groups:
            idx, lengths, tgt = history_rows(groups, shuffle=shuffle, seed=seed)
            cache[key] = (groups, torch.as_tensor(idx, device=device), lengths,
                          torch.as_tensor(tgt, device=device))
            while len(cache) > 4:                      # train, val, test of the current fold
                cache.pop(next(iter(cache)))
        _, idx, lengths, tgt = cache[key]
        for s in range(0, len(lengths), chunk):
            e = min(s + chunk, len(lengths))
            Lc = int(lengths[s])                       # sorted desc: first is longest
            X = x[idx[s:e, :Lc]]                       # [c, Lc, d]
            packed = tnn.utils.rnn.pack_padded_sequence(
                X, torch.as_tensor(lengths[s:e]), batch_first=True, enforce_sorted=True)
            _, (h, _) = lstm(packed)
            out[tgt[s:e]] = h[-1].to(out.dtype)
        return out
    return run


# ----------------------------------------------------------------------------- concat fusion
class ConcatFusion(tnn.Module):
    """h = W [h_GAT ; h_LSTM] + b, width = classifier input width."""
    def __init__(self, lstm_dim, gat_dim):
        super().__init__()
        self.proj = tnn.Linear(gat_dim + lstm_dim, gat_dim)
        self.last_lstm_weight = None

    def forward(self, lstm_features, gat_features):
        return self.proj(torch.cat([gat_features, lstm_features], dim=1))


# ----------------------------------------------------------------------------- MLP encoder
class MLPEncoder(tnn.Module):
    """Drop-in for nn.LSTM(...) in the Sequential model: per-node MLP, no order."""
    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True,
                 bidirectional=False, dropout=0.0, **kw):
        super().__init__()
        self.hidden_size, self.bidirectional = hidden_size, False
        self.net = tnn.Sequential(tnn.Linear(input_size, hidden_size), tnn.LeakyReLU(),
                                  tnn.Linear(hidden_size, hidden_size))

    def forward(self, x):
        return self.net(x)


class _NNShim:
    """Module-level stand-in for torch.nn inside one model file: nn.LSTM -> MLPEncoder."""
    LSTM = MLPEncoder
    def __getattr__(self, name):
        return getattr(tnn, name)


# ----------------------------------------------------------------------------- apply
def apply_ablation(mod, model, ablation, seed=0):
    if ablation in (None, "none"):
        return mod
    if model not in ALLOWED[ablation]:
        raise SystemExit(f"ablation '{ablation}' does not apply to model '{model}' "
                         f"(allowed: {sorted(ALLOWED[ablation])})")
    if ablation == "shuffled_history":
        mod._run_lstm_over_groups = make_history_runner(shuffle=True, seed=seed)
    elif ablation == "concat_fusion":
        mod.CrossAttentionFusion = ConcatFusion
    elif ablation == "mlp_encoder":
        orig = mod._run_lstm_over_groups
        mod.nn = _NNShim()
        mod._run_lstm_over_groups = (lambda lstm, x, groups, device:
                                     lstm(x) if isinstance(lstm, MLPEncoder) else orig(lstm, x, groups, device))
    return mod


# ----------------------------------------------------------------------------- measurements
class Meter:
    """Times the test-ensemble call and records graphs built during a run."""
    def __init__(self):
        self.infer_seconds = 0.0
        self.graphs = []

    def wrap_inference(self, mod):
        for name in ("run_test_ensemble_lstm", "run_test_ensemble"):
            f = getattr(mod, name, None)
            if callable(f) and not getattr(f, "_metered", False):
                def timed(*a, _f=f, **k):
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                    t0 = time.time(); r = _f(*a, **k)
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                    self.infer_seconds += time.time() - t0
                    return r
                timed._metered = True
                setattr(mod, name, timed)

    def wrap_graphs(self, *mods):
        for m in mods:
            f = getattr(m, "build_graph_edges", None)
            if callable(f) and not getattr(f, "_metered", False):
                def logged(strategy, df_raw, *a, _f=f, **k):
                    ei = _f(strategy, df_raw, *a, **k)
                    n = len(df_raw); E = int(ei.size(1))
                    loops = int((ei[0] == ei[1]).sum())
                    self.graphs.append({"strategy": strategy, "n_nodes": n, "n_edges_directed": E,
                                        "n_self_loops": loops,
                                        "mean_degree_incl_self_loops": E / max(n, 1),
                                        "mean_degree_excl_self_loops": (E - loops) / max(n, 1)})
                    return ei
                logged._metered = True
                setattr(m, "build_graph_edges", logged)
