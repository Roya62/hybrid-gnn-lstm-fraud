"""Checks for ablations.py (CPU, synthetic tensors, real model classes).

  python tests/test_ablations.py
"""
import importlib, os, sys
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import ablations as A


def check_history_equivalence():
    """Ordered per-target histories == the main runs' causal LSTM outputs."""
    torch.manual_seed(0)
    sys.path.insert(0, os.path.join(REPO, "ibm"))
    seq = importlib.import_module("lstm_gat_sequential_model")
    lstm = torch.nn.LSTM(7, 5, batch_first=True)
    x = torch.randn(40, 7)
    groups = [list(range(0, 12)), list(range(12, 13)), list(range(13, 33)), list(range(33, 40))]
    ref = seq._run_lstm_over_groups(lstm, x, groups, torch.device("cpu"))
    got = A.make_history_runner(shuffle=False, chunk=7)(lstm, x, groups, torch.device("cpu"))
    assert torch.allclose(ref, got, atol=1e-5), (ref - got).abs().max()
    # shuffled: first transaction of each window has no history -> identical; others differ
    sh = A.make_history_runner(shuffle=True, seed=1)(lstm, x, groups, torch.device("cpu"))
    firsts = [g[0] for g in groups]
    assert torch.allclose(ref[firsts], sh[firsts], atol=1e-5)
    assert not torch.allclose(ref, sh, atol=1e-4)
    # no future access: every history row contains only earlier positions of its window
    idx, lengths, tgt = A.history_rows(groups, shuffle=True, seed=3)
    pos = {n: (gi, p) for gi, g in enumerate(groups) for p, n in enumerate(g)}
    for r in range(len(tgt)):
        L = lengths[r]; row = idx[r, :L]
        assert row[-1] == tgt[r]
        gi, pt = pos[tgt[r]]
        assert sorted(pos[n][1] for n in row[:-1]) == list(range(pt)) and all(pos[n][0] == gi for n in row)
    # gradients flow
    lstm.zero_grad(); got.sum().backward() if got.requires_grad else None
    print("shuffled_history: ordered == original causal LSTM; no future access; OK")


def check_models(dataset):
    for k in list(sys.modules):
        if k in ("lstm_gat_sequential_model", "lstm_gat_parallel_model", "config", "utils"):
            del sys.modules[k]
    sys.path.insert(0, os.path.join(REPO, dataset))
    par = importlib.import_module("lstm_gat_parallel_model")
    seq = importlib.import_module("lstm_gat_sequential_model")
    A.apply_ablation(par, "par", "concat_fusion")
    A.apply_ablation(seq, "seq", "mlp_encoder")
    N = 30
    ei = torch.randint(0, N, (2, 80))
    groups = [list(range(0, 10)), list(range(10, 30))]
    if dataset == "ibm":
        kw = dict(dense_in_dim=6, high_card_cols=["a"], low_card_cols=["b"],
                  factor_cardinalities={"a": 5, "b": 3}, hidden=8, heads=2)
        xs = (torch.randn(N, 6), torch.randint(0, 5, (N, 1)), torch.randint(0, 3, (N, 1)))
        P, S = par.LSTMGATParallelFraudModel(**kw), seq.LSTMGATFraudModel(**kw)
    else:
        kw = dict(cardinalities={"a": 5, "b": 3}, cat_cols=["a", "b"], num_input_dim=6, hidden=8, heads=2)
        xs = ({"a": torch.randint(0, 5, (N,)), "b": torch.randint(0, 3, (N,))}, torch.randn(N, 6))
        P = par.LSTMGATParFraudModel(**kw)
        S = getattr(seq, [n for n in dir(seq) if n.startswith("LSTMGAT") and "Model" in n][0])(**kw)
    assert isinstance(P.fusion, A.ConcatFusion), type(P.fusion)
    assert isinstance(S.lstm, A.MLPEncoder), type(S.lstm)
    yp, ys = P(*xs, ei, groups), S(*xs, ei, groups)
    assert yp.shape == (N,) and ys.shape == (N,)
    (yp.sum() + ys.sum()).backward()
    print(f"{dataset}: concat_fusion and mlp_encoder build, run forward/backward; OK")


if __name__ == "__main__":
    check_history_equivalence()
    check_models("ibm")
    check_models("sparkov")
