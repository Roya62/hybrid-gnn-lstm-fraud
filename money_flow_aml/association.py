"""association.py: does multi-hop proximity to laundering carry signal, and is a GNN
better than simply flagging proximity?

1. Exposure analysis (before any model is trained)
   Seed accounts: accounts in a laundering transaction of the TRAINING period.
   For every other account active in the TEST period, its hop distance to the seeds
   is computed on the training-period graph, downstream (money flowed from a seed to
   it), upstream (its money flowed to a seed) and undirected. The table reports the
   share of accounts at each distance that take part in test-period laundering, and
   its lift over the base rate. If the lift falls to about 1 after one hop, deeper
   message passing has little to gain.

2. Guilt-by-association baseline
   Scores each transaction by how close its sender or receiver is to a seed account
   on the graph of all edges up to the end of the transaction's day. It uses the same
   information as the GNNs but no learning: the comparison shows whether the GNN
   learns more than "connected to a known launderer".
Only training-period labels are used in both analyses.
"""
import numpy as np
import scipy.sparse as sp


def _adj(src, dst, n):
    a = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
    a.data[:] = 1.0
    return a


def hop_distance(seed_mask, src, dst, n, max_hops, direction):
    """Distance (in hops) from the seed set to every account; max_hops + 1 if farther.
    direction: 'downstream' follows money (seed -> x), 'upstream' goes against it,
    'undirected' ignores direction."""
    A = _adj(src, dst, n)
    M = {"downstream": A.T.tocsr(), "upstream": A, "undirected": ((A + A.T) > 0).astype(np.float32).tocsr()}[direction]
    dist = np.full(n, max_hops + 1, dtype=np.int16)
    dist[seed_mask] = 0
    frontier = seed_mask.astype(np.float32)
    for k in range(1, max_hops + 1):
        reach = (M @ frontier) > 0
        new = reach & (dist > k)
        dist[new] = k
        frontier = new.astype(np.float32)
        if not new.any():
            break
    return dist


def exposure_table(B, cfg):
    tr, te = B["split"] == 0, B["split"] == 2
    n = B["n_nodes"]
    seeds = np.zeros(n, bool)
    lt = tr & (B["y"] == 1)
    seeds[B["src"][lt]] = True; seeds[B["dst"][lt]] = True
    active = np.zeros(n, bool); active[B["src"][te]] = True; active[B["dst"][te]] = True
    target = np.zeros(n, bool)
    lte = te & (B["y"] == 1)
    target[B["src"][lte]] = True; target[B["dst"][lte]] = True
    pop = active & ~seeds
    base = target[pop].mean() if pop.any() else float("nan")
    rows = []
    for direction in ("downstream", "upstream", "undirected"):
        dist = hop_distance(seeds, B["src"][tr], B["dst"][tr], n, cfg.HOP_MAX, direction)
        for k in range(1, cfg.HOP_MAX + 2):
            m = pop & (dist == k)
            rate = target[m].mean() if m.any() else float("nan")
            rows.append({"direction": direction,
                         "hop_distance": str(k) if k <= cfg.HOP_MAX else f">{cfg.HOP_MAX} or unreachable",
                         "accounts": int(m.sum()), "laundering_accounts": int(target[m].sum()),
                         "laundering_rate": rate, "lift_over_base": rate / base if base > 0 else float("nan")})
    import pandas as pd
    t = pd.DataFrame(rows)
    t.attrs["base_rate"] = base; t.attrs["seed_accounts"] = int(seeds.sum())
    return t


def heuristic_scores(B, cfg):
    """Guilt-by-association score per transaction, for validation and test rows:
    (H + 1 - d) / (H + 1), where d = min hop distance (undirected) of sender or receiver
    to a training-period laundering account, on the graph up to the end of the day."""
    n, H = B["n_nodes"], cfg.HOP_MAX
    seeds = np.zeros(n, bool)
    lt = (B["split"] == 0) & (B["y"] == 1)
    seeds[B["src"][lt]] = True; seeds[B["dst"][lt]] = True
    score = np.zeros(len(B["y"]), np.float32)
    t = B["t_min"]
    for d in np.unique(B["day"][B["split"] > 0]):
        rows = np.where((B["day"] == d) & (B["split"] > 0))[0]
        hi = int(np.searchsorted(t, B["day_end_min"][d], "right"))
        dist = hop_distance(seeds, B["src"][:hi], B["dst"][:hi], n, H, "undirected")
        dmin = np.minimum(dist[B["src"][rows]], dist[B["dst"][rows]]).astype(np.float32)
        score[rows] = (H + 1 - dmin) / (H + 1)
    return score[B["split"] == 1], score[B["split"] == 2]
