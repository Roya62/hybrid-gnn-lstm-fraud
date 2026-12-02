"""Checks of the graph variants (CPU, seconds):  python tests/test_graphs.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from association import hop_distance  # noqa: E402
from graphs import message_edges, shuffled_receivers  # noqa: E402

rng = np.random.default_rng(0)
src = rng.integers(0, 50, 2000); dst = rng.integers(0, 50, 2000); day = np.sort(rng.integers(0, 5, 2000))

# 1. the shuffle keeps every sender's and receiver's degree in every day, and changes the pairing
sd = shuffled_receivers(dst, day, seed=1)
for d in range(5):
    m = day == d
    assert np.array_equal(np.bincount(dst[m], minlength=50), np.bincount(sd[m], minlength=50))
assert (sd != dst).mean() > 0.5
print("shuffle keeps degrees per day and changes", f"{(sd != dst).mean():.0%}", "of receivers: ok")

# 2. message directions: 'in' delivers sender -> receiver, 'out' receiver -> sender
s, t = torch.tensor([0, 1]), torch.tensor([1, 2])
e = message_edges(s, t, "directed")
assert torch.equal(e["in"][0], s) and torch.equal(e["in"][1], t)
assert torch.equal(e["out"][0], t) and torch.equal(e["out"][1], s)
assert len(message_edges(s, t, "undirected")["both"][0]) == 4
print("message directions: ok")

# 3. hop distances on the chain A -> B -> C -> D, seed = A
chain_s, chain_d = np.array([0, 1, 2]), np.array([1, 2, 3])
seed = np.array([True, False, False, False])
assert hop_distance(seed, chain_s, chain_d, 4, 4, "downstream").tolist() == [0, 1, 2, 3]
assert hop_distance(seed, chain_s, chain_d, 4, 4, "upstream").tolist() == [0, 5, 5, 5]
print("hop distances on A -> B -> C -> D: ok")
