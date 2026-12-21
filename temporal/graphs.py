"""
graphs.py: causal versions of the three graph construction strategies.

Every edge points from an EARLIER transaction to a LATER one (src < dst in
chronological node ids), so in message passing a transaction only receives
information from its past. The construction rules follow the original
builders (utils._build_multi_relation_edges, _build_faiss_edges,
_build_intra_group_edges) with these differences, documented in
TEMPORAL_PROTOCOL.md:

  * edges are directed past -> present instead of undirected;
  * k "nearest temporal neighbours" means the k PRECEDING transactions of the
    group (the original linked k preceding and k following);
  * relation groups are not thinned to max_group_size: each node has at most k
    incoming chain edges per relation anyway, so the cap is not needed for memory;
  * the similarity neighbours of a transaction (k-NN and intra-group cosine) are
    chosen among earlier transactions only: among all earlier transactions in
    chronological blocks (k-NN), or among the card's INTRA_MAX_GROUP_SIZE
    preceding transactions (intra-group; the original compared a random sample
    of INTRA_MAX_GROUP_SIZE transactions of the card with each other).

All builders are vectorised so that they run on the full IBM data (24.4M nodes).
Self-loops are not stored: GATv2Conv adds them.
"""
import time

import numpy as np
import pandas as pd


def _group_codes(*cols):
    """One int64 group code per row for the combination of the given columns."""
    code = np.zeros(len(cols[0]), dtype=np.int64)
    for c in cols:
        f, uniq = pd.factorize(pd.Series(np.asarray(c)), use_na_sentinel=False)
        code = code * (len(uniq) + 1) + f
    return code


def chain_edges(group, k):
    """Each node <- its k preceding nodes of the same group (node ids are chronological)."""
    group = np.asarray(group)
    order = np.argsort(group, kind="stable")       # within a group: ascending node id = time order
    g = group[order]
    src, dst = [], []
    for s in range(1, k + 1):
        if len(order) <= s:
            break
        same = g[s:] == g[:-s]
        src.append(order[:-s][same]); dst.append(order[s:][same])
    if not src:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(src).astype(np.int64), np.concatenate(dst).astype(np.int64)


def global_time_edges(n, k):
    src = np.concatenate([np.arange(n - s) for s in range(1, k + 1) if n > s] or [np.zeros(0, np.int64)])
    dst = np.concatenate([np.arange(s, n) for s in range(1, k + 1) if n > s] or [np.zeros(0, np.int64)])
    return src.astype(np.int64), dst.astype(np.int64)


def knn_edges_causal(feat, k, block, hnsw_m=32, ef_search=64, max_blocks=None, verbose=True):
    """Each node <- its k most similar EARLIER nodes (inner product of L2-normalised
    features, FAISS HNSW as in the original). Nodes are added to the index in
    chronological blocks; a block is searched against all earlier blocks before it is
    added, so a node never links to a later one. Nodes in the same block are not
    candidates for each other (approximation; small blocks keep it negligible)."""
    import faiss
    x = np.ascontiguousarray(feat, dtype="float32").copy()
    faiss.normalize_L2(x)
    index = faiss.IndexHNSWFlat(x.shape[1], hnsw_m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efSearch = ef_search
    src, dst = [], []
    n = len(x); t0 = time.time()
    n_blocks = (n + block - 1) // block
    for b, a in enumerate(range(0, n, block)):
        if max_blocks is not None and b >= max_blocks:
            break
        e = min(n, a + block)
        if index.ntotal > 0:
            _, nb = index.search(x[a:e], k)
            rows = np.repeat(np.arange(a, e), k); cols = nb.reshape(-1)
            ok = cols >= 0
            src.append(cols[ok].astype(np.int64)); dst.append(rows[ok].astype(np.int64))
        index.add(x[a:e])
        if verbose and (b % 50 == 0 or e == n):
            print(f"    k-NN block {b + 1}/{n_blocks}: {e:,} nodes indexed, {time.time() - t0:.0f}s")
    if not src:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(src), np.concatenate(dst)


def intra_similarity_edges(card, feat, window, k, threshold, chunk=20_000, device=None):
    """Each node <- up to k of the `window` preceding transactions of its card whose cosine
    similarity exceeds `threshold` (top k by similarity, then thresholded, as in the
    original). Computed in chunks with torch (GPU if available)."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    card = np.asarray(card); n = len(card)
    order = np.lexsort((np.arange(n), card))      # (card, time)
    f = torch.as_tensor(np.asarray(feat, dtype=np.float32)[order], device=device)
    f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-12)    # zero rows -> similarity 0, as sklearn
    c = torch.as_tensor(card[order], device=device)
    offs = torch.arange(1, window + 1, device=device)
    src, dst = [], []
    for a in range(0, n, chunk):
        i = torch.arange(a, min(n, a + chunk), device=device)
        j = i[:, None] - offs[None, :]                           # [C, window] candidate earlier positions
        valid = (j >= 0) & (c[j.clamp_min(0)] == c[i][:, None])
        sim = (f[i][:, None, :] * f[j.clamp_min(0)]).sum(-1)
        sim = torch.where(valid, sim, torch.full_like(sim, -2.0))
        kk = min(k, window)
        top, arg = sim.topk(kk, dim=1)
        keep = top > threshold
        jj = torch.gather(j, 1, arg)[keep]; ii = i[:, None].expand(-1, kk)[keep]
        src.append(jj.cpu().numpy()); dst.append(ii.cpu().numpy())
    src = order[np.concatenate(src)] if src else np.zeros(0, np.int64)
    dst = order[np.concatenate(dst)] if dst else np.zeros(0, np.int64)
    return src.astype(np.int64), dst.astype(np.int64)


def build_causal_edges(strategy, df, features, cfg, verbose=True, knn_max_blocks=None):
    """Directed edges (src -> dst, src < dst) for one strategy, deduplicated."""
    n = len(df); parts = []; t0 = time.time()

    def multi_relation():
        for spec in cfg.MULTI_REL_SPECS:
            if spec["col"] in df.columns:
                parts.append(chain_edges(_group_codes(df[spec["col"]].to_numpy()), spec.get("k", 1)))
        if getattr(cfg, "ADD_GLOBAL_TIME_EDGES", False) and cfg.GLOBAL_TIME_K > 0:
            parts.append(global_time_edges(n, cfg.GLOBAL_TIME_K))

    if strategy == "multi_relation":
        multi_relation()
    elif strategy == "hybrid":
        multi_relation()
        parts.append(knn_edges_causal(features.similarity_matrix(), cfg.FAISS_K, cfg.KNN_BLOCK,
                                      cfg.FAISS_HNSW_M, cfg.FAISS_EF_SEARCH, max_blocks=knn_max_blocks,
                                      verbose=verbose))
    elif strategy == "intra_group":
        card = _group_codes(df[cfg.INTRA_GROUP_KEY].to_numpy())
        parts.append(chain_edges(card, cfg.INTRA_K_TEMPORAL))
        parts.append(intra_similarity_edges(card, features.similarity_matrix(), cfg.INTRA_MAX_GROUP_SIZE,
                                            cfg.INTRA_K_SIMILAR, cfg.INTRA_SIM_THRESHOLD))
        for sub in (cfg.INTRA_SUB_RELATION_COLS or []):
            if sub in df.columns:
                parts.append(chain_edges(_group_codes(card, df[sub].to_numpy()), 1))
    else:
        raise ValueError(f"unknown strategy {strategy}")
    src = np.concatenate([p[0] for p in parts]); dst = np.concatenate([p[1] for p in parts])
    key = np.unique(src * np.int64(n) + dst)
    src, dst = key // n, key % n
    assert np.all(src < dst), "a non-causal edge was built"
    if verbose:
        deg = np.bincount(dst, minlength=n)
        print(f"  [{strategy}] {n:,} nodes, {len(src):,} directed edges, in-degree mean {deg.mean():.2f} "
              f"max {deg.max()}, {time.time() - t0:.0f}s")
    return src, dst


def graph_stats(strategy, src, dst, n, split):
    deg = np.bincount(dst, minlength=n)
    rows = []
    for name, nodes in (("all", np.arange(n)), ("train", split.train), ("val", split.val), ("test", split.test)):
        d = deg[nodes]
        rows.append({"strategy": strategy, "nodes": name, "n_nodes": len(nodes),
                     "in_edges": int(d.sum()), "mean_in_degree": float(d.mean()),
                     "max_in_degree": int(d.max()), "share_no_in_edge": float((d == 0).mean())})
    return rows
