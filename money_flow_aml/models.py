"""models.py: transaction-level classifiers with and without the money-flow graph.

Every model scores a transaction u -> v as
    score = MLP([context_u, context_v, encode(transaction)])
and the models differ only in the account context:
  MLPModel      no context (the transaction alone)
  FlowGNN       account embeddings from message passing on the money-flow graph;
                the graph variant decides which directions messages travel in.

The direction-aware ('directed') layer has separate message functions for incoming
and outgoing money, combined per node (as in directed GNNs such as Dir-GNN):
    h_v <- LayerNorm(h_v + ReLU(W [h_v ; m_in(v) ; m_out(v)]))
With L layers, each account's embedding summarises flows up to L hops away
(for example A -> B -> C -> D for L = 3 seen from D).
No label is ever an input: node inputs are degrees, edge inputs are transaction features.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GINEConv

from graphs import message_edges


class TxnEncoder(nn.Module):
    """Numeric features and embedded categoricals of one transaction."""
    def __init__(self, n_num, cardinalities, emb_dim=4):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, emb_dim) for c in cardinalities])
        self.out_dim = n_num + emb_dim * len(cardinalities)

    def forward(self, xn, xc):
        return torch.cat([xn] + [e(xc[..., i]) for i, e in enumerate(self.embs)], dim=-1)


def head(in_dim, hidden, dropout):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden // 2, 1))


class MLPModel(nn.Module):
    """No graph: classifies each transaction from its own features."""
    def __init__(self, n_num, cardinalities, cfg):
        super().__init__()
        self.enc = TxnEncoder(n_num, cardinalities, cfg.CAT_EMB_DIM)
        layers, prev = [], self.enc.out_dim
        for h in cfg.MLP_HIDDEN:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(cfg.DROPOUT)]; prev = h
        self.net = nn.Sequential(*layers, nn.Linear(prev, 1))

    def forward(self, xn, xc):
        return self.net(self.enc(xn, xc)).squeeze(-1)


def _conv(kind, H, edge_dim, heads):
    if kind == "gine":
        return GINEConv(nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, H)), edge_dim=edge_dim)
    if kind == "gatv2":
        return GATv2Conv(H, H // heads, heads=heads, edge_dim=edge_dim)
    raise ValueError(kind)


class FlowGNN(nn.Module):
    """Message passing on the money-flow graph, then transaction scoring."""
    def __init__(self, n_num, cardinalities, cfg, variant="directed", layers=2):
        super().__init__()
        H, E = cfg.GNN_HIDDEN, cfg.EDGE_DIM
        self.variant = variant
        self.enc = TxnEncoder(n_num, cardinalities, cfg.CAT_EMB_DIM)
        self.edge_proj = nn.Sequential(nn.Linear(self.enc.out_dim, E), nn.ReLU())
        self.node_in = nn.Linear(3, H)                       # [1, log in-degree, log out-degree]
        dirs = {"undirected": ["both"], "incoming": ["in"], "outgoing": ["out"],
                "directed": ["in", "out"], "shuffled": ["in", "out"]}[variant]
        self.dirs = dirs
        self.convs = nn.ModuleList([nn.ModuleDict({d: _conv(cfg.GNN_OPERATOR, H, E, cfg.GAT_HEADS) for d in dirs})
                                    for _ in range(layers)])
        self.combine = nn.ModuleList([nn.Linear(H * (1 + len(dirs)), H) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(H) for _ in range(layers)])
        self.dropout = cfg.DROPOUT
        self.cls = head(2 * H + E, cfg.HEAD_HIDDEN, cfg.DROPOUT)

    def node_embeddings(self, n_nodes, src, dst, xn, xc):
        """src, dst: the message-passing graph (for 'shuffled', the rewired receivers)."""
        e = self.edge_proj(self.enc(xn, xc))
        ones = torch.ones(len(src), device=src.device)
        indeg = torch.zeros(n_nodes, device=src.device).index_add_(0, dst, ones)
        outdeg = torch.zeros(n_nodes, device=src.device).index_add_(0, src, ones)
        h = self.node_in(torch.stack([torch.ones_like(indeg), torch.log1p(indeg), torch.log1p(outdeg)], 1))
        edges = message_edges(src, dst, self.variant)
        attr = {"in": e, "out": e, "both": torch.cat([e, e]) if "both" in edges else None}
        for convs, comb, norm in zip(self.convs, self.combine, self.norms):
            msgs = [convs[d](h, torch.stack(edges[d]), attr[d]) for d in self.dirs]
            upd = comb(torch.cat([h] + msgs, dim=-1))
            h = norm(h + F.dropout(F.relu(upd), self.dropout, self.training))
        return h

    def score(self, h, src, dst, xn, xc):
        """src, dst: the real sender and receiver of the scored transactions."""
        e = self.edge_proj(self.enc(xn, xc))
        return self.cls(torch.cat([h[src], h[dst], e], dim=-1)).squeeze(-1)
