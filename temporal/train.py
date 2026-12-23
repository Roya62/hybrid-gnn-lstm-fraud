"""
train.py: training-target sampling, mini-batch training with early stopping,
natural-prevalence evaluation.

Training targets are drawn from the training period only: every fraud and
TARGET_RATIO legitimate transactions per fraud (re-drawn each epoch by
default). Sampling decides only which transactions contribute to the loss;
all transactions stay in the graph and in the LSTM histories.

Early stopping monitors validation AP on all validation frauds plus a fixed
random share of legitimate validation transactions, weighted back to the
natural prevalence (weight 1/share). The decision threshold is chosen on the
FULL validation set (max F1) and then applied unchanged to the full test set.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from temporal.models import KINDS


def sample_targets(train_nodes, y, ratio, rng):
    pos = train_nodes[y[train_nodes] == 1]
    neg = train_nodes[y[train_nodes] == 0]
    n_neg = min(len(neg), int(round(ratio * len(pos))))
    t = np.concatenate([pos, rng.choice(neg, size=n_neg, replace=False)])
    rng.shuffle(t)
    return t


def pos_weight_for(scheme, ratio):
    if scheme == "none":
        return None
    if scheme == "sqrt":
        return float(np.sqrt(ratio))
    if scheme == "balanced":
        return float(ratio)
    raise ValueError(f"unknown class weight {scheme}")


def monitor_set(val_nodes, y, fraction, rng):
    """All validation frauds and a share of legitimate ones; weights restore the prevalence."""
    if fraction >= 1.0:
        return val_nodes, np.ones(len(val_nodes))
    pos = val_nodes[y[val_nodes] == 1]; neg = val_nodes[y[val_nodes] == 0]
    neg = np.sort(rng.choice(neg, size=max(1, int(round(fraction * len(neg)))), replace=False))
    nodes = np.sort(np.concatenate([pos, neg]))
    w = np.where(y[nodes] == 1, 1.0, 1.0 / fraction)
    return nodes, w


def batch_sizes(name, cfg):
    lstm = KINDS[name][1]
    return (cfg.LSTM_BATCH_SIZE if lstm else cfg.BATCH_SIZE,
            cfg.LSTM_EVAL_BATCH_SIZE if lstm else cfg.EVAL_BATCH_SIZE)


@torch.no_grad()
def predict(model, name, nodes, builder, store, cfg, device, use_amp):
    model.eval()
    use_graph, use_lstm = KINDS[name]
    _, bs = batch_sizes(name, cfg)
    out = np.empty(len(nodes), dtype=np.float32)
    for a in range(0, len(nodes), bs):
        rows, ei, groups, trow = builder.build(nodes[a:a + bs], use_graph, use_lstm)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = store.forward(model, name, rows, ei, groups)
        out[a:a + bs] = torch.sigmoid(logits[trow].float()).cpu().numpy()
    return out


def train_model(model, name, y, split, builder, store, cfg, device, rng, max_steps_per_epoch=None, log=print):
    use_graph, use_lstm = KINDS[name]
    bs, _ = batch_sizes(name, cfg)
    use_amp = bool(getattr(cfg, "USE_AMP", False)) and device.type == "cuda"
    pw = pos_weight_for(cfg.CLASS_WEIGHT, cfg.TARGET_RATIO)
    crit = nn.BCEWithLogitsLoss(pos_weight=None if pw is None else torch.tensor([pw], device=device))
    opt = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=20, T_mult=2, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    mon_nodes, mon_w = monitor_set(split.val, y, cfg.MONITOR_LEGIT_FRACTION, np.random.default_rng(cfg.SEED + 7))
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device)
    targets = sample_targets(split.train, y, cfg.TARGET_RATIO, rng)
    best_ap, best_state, best_epoch, bad, hist = -1.0, None, 0, 0, []
    for ep in range(1, cfg.T_MAX_EPOCHS + 1):
        if cfg.RESAMPLE_EACH_EPOCH and ep > 1:
            targets = sample_targets(split.train, y, cfg.TARGET_RATIO, rng)
        else:
            rng.shuffle(targets)
        model.train(); t0 = time.time(); losses = []
        for s, a in enumerate(range(0, len(targets), bs)):
            if max_steps_per_epoch is not None and s >= max_steps_per_epoch:
                break
            tb = targets[a:a + bs]
            rows, ei, groups, trow = builder.build(tb, use_graph, use_lstm)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = store.forward(model, name, rows, ei, groups)[trow]
                loss = crit(logits.float(), y_t[torch.as_tensor(tb, device=device)])
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            losses.append(loss.detach().item())
        sch.step(ep + 1e-8)
        p = predict(model, name, mon_nodes, builder, store, cfg, device, use_amp)
        ap = average_precision_score(y[mon_nodes], p, sample_weight=mon_w)
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_ap_monitor": ap,
                     "n_targets": len(targets), "seconds": time.time() - t0})
        log(f"    epoch {ep:3d}  loss {np.mean(losses):.4f}  monitor AP {ap:.4f}  ({time.time() - t0:.0f}s)")
        if ap > best_ap + 1e-6:
            best_ap, best_state, best_epoch, bad = ap, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= cfg.T_PATIENCE:
                log(f"    early stop at epoch {ep} (best {best_epoch})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist, best_epoch, use_amp


def max_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    if len(thr) == 0:
        return 0.5
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[int(np.nanargmax(f1[:-1]))])


def metrics_at(y, p, thr):
    y = np.asarray(y).astype(int); pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    two = len(np.unique(y)) == 2
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "ap": float(average_precision_score(y, p)) if two else float("nan"),
            "auc": float(roc_auc_score(y, p)) if two else float("nan"),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "prevalence": float(y.mean())}
