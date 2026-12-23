"""
batching.py: mini-batches over the full causal graph.

For a batch of target transactions the model receives
  * the 2-hop PAST neighbourhood of the targets (all incoming edges of the
    targets and of their in-neighbours; incoming edges always come from earlier
    transactions), which is exactly the receptive field of a two-layer GAT on
    the full graph, so a target's score does not depend on which other targets
    share its batch (tested against a full-graph forward pass);
  * for LSTM models, the history window of every node in that neighbourhood:
    the node itself and its SEQ_WINDOW - 1 preceding transactions on the same
    card, whether or not those are training targets.

Rows of the model input are laid out window by window; the last row of a
window is the node itself (its "anchor row"). Graph edges connect anchor rows
only. The LSTM output of a node is the output at the last position of its own
window, i.e. it is computed from earlier transactions and itself only.
"""
import numpy as np
import torch
import torch.nn as nn


class GraphIndex:
    """Incoming-edge CSR on a device."""

    def __init__(self, src, dst, n, device):
        order = np.argsort(dst, kind="stable")
        self.col = torch.as_tensor(src[order], dtype=torch.long, device=device)
        counts = np.bincount(dst, minlength=n)
        rowptr = np.zeros(n + 1, dtype=np.int64); np.cumsum(counts, out=rowptr[1:])
        self.rowptr = torch.as_tensor(rowptr, device=device)
        self.n = n

    def in_edges(self, nodes):
        """(src, position of dst in `nodes`) for every incoming edge of `nodes`."""
        start = self.rowptr[nodes]; deg = self.rowptr[nodes + 1] - start
        total = int(deg.sum())
        if total == 0:
            z = torch.zeros(0, dtype=torch.long, device=nodes.device)
            return z, z
        seg = torch.repeat_interleave(torch.arange(len(nodes), device=nodes.device), deg)
        first = torch.cumsum(deg, 0) - deg
        off = torch.arange(total, device=nodes.device) - first[seg]
        return self.col[start[seg] + off], seg


class BatchBuilder:
    def __init__(self, n, device, graph=None, seq=None, window=1, hops=2):
        self.n, self.device, self.graph, self.window, self.hops = n, device, graph, window, hops
        if seq is not None:
            t = lambda a: torch.as_tensor(a, dtype=torch.long, device=device)
            self.seq_order, self.seq_pos, self.seq_start = t(seq.order), t(seq.pos), t(seq.start)

    def neighbourhood(self, targets):
        """Nodes needed for the targets (sorted global ids) and the edges among them (global ids)."""
        if self.graph is None:
            return targets, None
        frontier, srcs, dsts = targets, [], []
        for _ in range(self.hops):
            s, seg = self.graph.in_edges(frontier)
            srcs.append(s); dsts.append(frontier[seg])
            frontier = torch.unique(s)
        nodes = torch.unique(torch.cat([targets] + srcs))
        src, dst = torch.cat(srcs), torch.cat(dsts)
        key = torch.unique(src * self.n + dst)                    # a node reached twice: one copy of its edges
        return nodes, (key // self.n, key % self.n)

    def windows(self, nodes):
        """History windows of `nodes`: [G, W] node ids (-1 = padding) and lengths."""
        W = self.window
        p, s = self.seq_pos[nodes], self.seq_start[nodes]
        L = torch.clamp(p - s + 1, max=W)
        base = p - L + 1
        ar = torch.arange(W, device=nodes.device)
        mask = ar[None, :] < L[:, None]
        idx = torch.where(mask, base[:, None] + ar[None, :], torch.zeros_like(mask, dtype=torch.long))
        return torch.where(mask, self.seq_order[idx], torch.full_like(idx, -1)), L

    def build(self, targets, use_graph, use_lstm):
        """Returns rows (global node id per input row), edge_index in row space or None,
        groups for the LSTM or None, and the row of each target."""
        targets = torch.as_tensor(targets, dtype=torch.long, device=self.device)
        nodes, edges = self.neighbourhood(targets) if use_graph else (torch.unique(targets), None)
        if use_lstm:
            win, L = self.windows(nodes)
            mask = win >= 0
            rows = win[mask]                                      # window by window
            offs = torch.cumsum(L, 0) - L
            anchor = offs + L - 1                                 # row of each node in `nodes`
            ar = torch.arange(self.window, device=self.device)
            gidx = torch.where(mask, offs[:, None] + ar[None, :], torch.full_like(win, -1))
            groups = {"index": gidx, "lengths": L}
        else:
            rows, anchor, groups = nodes, torch.arange(len(nodes), device=self.device), None
        local = lambda g: anchor[torch.searchsorted(nodes, g)]
        edge_index = torch.stack([local(edges[0]), local(edges[1])]) if edges is not None else None
        return rows, edge_index, groups, local(targets)


def run_lstm_windows(lstm, x, groups, device):
    """Vectorised equivalent of the models' _run_lstm_over_groups for window groups
    (tested equal): the LSTM output at each row's own position in its window."""
    idx, lengths = groups["index"], groups["lengths"]
    mask = idx >= 0
    padded = x[idx.clamp_min(0)] * mask.unsqueeze(-1).to(x.dtype)
    packed = nn.utils.rnn.pack_padded_sequence(padded, lengths.cpu(), batch_first=True, enforce_sorted=False)
    out, _ = lstm(packed)
    unpacked, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=idx.size(1))
    output = torch.zeros(x.size(0), lstm.hidden_size * (2 if lstm.bidirectional else 1), device=device)
    output[idx[mask]] = unpacked[mask].to(output.dtype)
    return output


def patch_lstm_runner(module):
    """Make a model module use run_lstm_windows for window groups (dict); list groups
    still go to the module's own function, so the original behaviour is unchanged."""
    if getattr(module, "_temporal_patched", False):
        return module
    original = module._run_lstm_over_groups

    def runner(lstm, x, groups, device):
        if isinstance(groups, dict):
            return run_lstm_windows(lstm, x, groups, device)
        return original(lstm, x, groups, device)
    module._run_lstm_over_groups = runner
    module._temporal_patched = True
    return module
