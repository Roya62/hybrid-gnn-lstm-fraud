"""
fixes.py — corrections for the IBM pipeline, applied WITHOUT editing the files
copied from the original project (config.py, utils.py, gatv2_model.py stay
byte-identical to the published code).

What is corrected here (see the code review, issues 3, 4 and 10):

  * Issue 10  IBM `Card` is a per-user card index (0, 1, 2 ...), not a unique
              card ID. `add_card_uid()` builds a real card ID ("User_Card") and
              IBMFraudConfigFixed uses it for intra_group edges, card-chain
              edges and LSTM sequences.
  * Issue 3   ibm/gatv2_model.py uses GATConv although it is labelled GATv2.
              `patch_gatv2_module()` swaps in GATv2Conv for a like-for-like
              baseline against the hybrids (which already use GATv2Conv).
  * Issue 4   utils.train_loop only early-stops when verbose=True (fold 1).
              `train_loop_fixed` is the same loop with the `break` fixed.

Everything is opt-in. Nothing here runs unless a script asks for it, so the
original/reference behaviour stays reproducible from the same branch.
Outputs of the fixed runs go to ../outcomes_fixed (never ../outcomes).
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch_geometric.nn import GATv2Conv
from sklearn.metrics import average_precision_score

from config import IBMFraudConfig
from utils import safe_inference

CARD_UID_COL = "card_uid"


def add_card_uid(df):
    """Add a globally unique card ID. Label-free: uses only User and Card."""
    df = df.copy()
    df[CARD_UID_COL] = df["User"].astype(str) + "_" + df["Card"].astype(str)
    return df


class IBMFraudConfigFixed(IBMFraudConfig):
    """IBMFraudConfig with the card key corrected and a separate output dir.
    Requires the dataframe to contain `card_uid` (call add_card_uid first)."""
    INTRA_GROUP_KEY = CARD_UID_COL
    SEQ_GROUP_KEY = CARD_UID_COL      # read by the LSTM models' sequence builder
    MULTI_REL_SPECS = [
        {"col": CARD_UID_COL,    "k": 1, "max_group_size": 500},
        {"col": "User",          "k": 1, "max_group_size": 500},
        {"col": "Merchant Name", "k": 1, "max_group_size": 500},
    ]
    OUTCOME_DIR = "../outcomes_fixed"


def train_loop_fixed(model, x_d_tr, x_h_tr, x_l_tr, y_tr_t, edge_tr,
                     x_d_va, x_h_va, x_l_va, y_va_np, edge_va,
                     cfg, device, verbose=False):
    """utils.train_loop with one change: early stopping applies in every fold."""
    pos = max(1, int(y_tr_t.sum().item())); neg = max(1, int(len(y_tr_t)-pos))
    pos_weight = torch.tensor([neg/pos], dtype=torch.float32, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt  = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    sch  = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=20, T_mult=2, eta_min=1e-5)
    use_amp = cfg.USE_AMP and device.type == "cuda"
    scaler  = GradScaler("cuda", enabled=use_amp)
    best_ap, best_state, no_improve = -1.0, None, 0

    def val_ap():
        probs = safe_inference(model, x_d_va, x_h_va, x_l_va, edge_va, device, use_amp)
        return average_precision_score(y_va_np, probs) if len(np.unique(y_va_np)) == 2 else 0.0

    for ep in range(1, cfg.MAX_EPOCHS+1):
        model.train(); opt.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=use_amp):
            loss = crit(model(x_d_tr, x_h_tr, x_l_tr, edge_tr), y_tr_t)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sch.step(ep+1e-8)
        if ep % cfg.EVAL_EVERY == 0:
            ap = val_ap()
            if ap > best_ap+1e-6:
                best_ap, best_state, no_improve = ap, copy.deepcopy(model.state_dict()), 0
            else:
                no_improve += 1
            if no_improve >= cfg.PATIENCE_CHECKS:
                if verbose:
                    print(f"  Early stop at epoch {ep}")
                break                                   # <- the fix (issue 4)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def patch_gatv2_module(gatv2_module, use_gatv2conv=True, fix_early_stop=True):
    """Make ibm/gatv2_model.py build a true GATv2 baseline and/or use the
    fixed training loop, without editing the file. Returns the module."""
    if use_gatv2conv:
        gatv2_module.GATConv = GATv2Conv       # name looked up when the model is built
    if fix_early_stop:
        gatv2_module.train_loop = train_loop_fixed
    gatv2_module.MODEL_ARCH = "gatv2conv" if use_gatv2conv else "gatconv"
    return gatv2_module


def patch_account_module(account_module, use_gatv2conv=True, fix_early_stop=True):
    """Same corrections for account_gat_homogeneous_model.py (it reuses
    GATFraudModel from gatv2_model and utils.train_loop)."""
    import gatv2_model
    if use_gatv2conv:
        gatv2_model.GATConv = GATv2Conv
    if fix_early_stop:
        account_module.train_loop = train_loop_fixed
    account_module.MODEL_ARCH = "account_gatv2conv" if use_gatv2conv else "account_gatconv"
    return account_module
