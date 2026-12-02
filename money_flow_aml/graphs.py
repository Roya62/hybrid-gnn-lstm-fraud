"""graphs.py: the directed money-flow graph and its variants.

Nodes are accounts (bank + account number); every transaction is a directed edge
sender -> receiver, carrying the transaction's features. The graph used to score a
transaction on day d holds all edges up to the end of day d and none after
(the same information rule as every other model in the study).

The degree-preserving shuffle is the key control: it keeps every account's number of
outgoing and incoming transactions per day, the edge features and the timing, but
reassigns receivers at random within each day. If the shuffled graph does as well as
the real one, the model gains from degree and activity, not from who sends money to whom.
"""
import numpy as np


def shuffled_receivers(dst, day, seed=0):
    """Permute receivers among the edges of each day. Out-degree of every sender and
    in-degree of every receiver (per day and overall) are unchanged; only the pairing
    of senders with receivers is randomised."""
    rng = np.random.default_rng(seed)
    out = dst.copy()
    bounds = np.flatnonzero(np.diff(day)) + 1           # rows are sorted by time, so days are contiguous
    for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(day)]):
        out[lo:hi] = rng.permutation(dst[lo:hi])
    return out


def message_edges(src, dst, variant):
    """Edge lists for message passing, as a dict {direction: (from_nodes, to_nodes)}.

    'in'  : along the money flow, the receiver aggregates from its senders
    'out' : against the money flow, the sender aggregates from its receivers
    'both': both directions with one shared message function (direction ignored)
    """
    if variant == "undirected":
        import torch
        return {"both": (torch.cat([src, dst]), torch.cat([dst, src]))}
    if variant == "incoming":
        return {"in": (src, dst)}
    if variant == "outgoing":
        return {"out": (dst, src)}
    if variant in ("directed", "shuffled"):
        return {"in": (src, dst), "out": (dst, src)}
    raise ValueError(f"unknown graph variant: {variant}")


def graph_statistics(src, dst, n_nodes):
    """Size and degree summary of a directed multigraph (numpy arrays)."""
    indeg = np.bincount(dst, minlength=n_nodes); outdeg = np.bincount(src, minlength=n_nodes)
    active = (indeg + outdeg) > 0
    key = np.unique(src.astype(np.int64) * n_nodes + dst)
    rkey = dst.astype(np.int64) * n_nodes + src
    recip = float(np.isin(key, np.unique(rkey)).mean()) if len(key) else float("nan")
    return {"accounts": int(active.sum()), "transactions": int(len(src)),
            "distinct_sender_receiver_pairs": int(len(key)),
            "self_loops": int((src == dst).sum()),
            "mean_out_degree": float(outdeg[active].mean()), "max_out_degree": int(outdeg.max()),
            "mean_in_degree": float(indeg[active].mean()), "max_in_degree": int(indeg.max()),
            "reciprocal_pair_share": recip}
