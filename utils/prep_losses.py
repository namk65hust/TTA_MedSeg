"""Loss terms and total-loss aggregation for the preparation phase.

Assembles:  L = L_seg
              + consistency_weight * consistency_loss      (SDF <-> seg, ramped)
              + args.consis_weight  * loss_sdf             (SDF regression)
              + lambda_global       * L_global             (heteroscedastic descriptors)
              + lambda_trans        * L_transform          (transform consistency)

L_seg is the original TransUNet objective (0.5*CE + 0.5*Dice). The SDF terms mirror
phase-2 (engine.py): normalised signed-distance MSE and the sigmoid(-1500*sdf)
consistency against the seg logits. L_global is a Kendall-&-Gal heteroscedastic
regression of the probabilistic descriptor heads against mask-derived ground truth.
Returns a flat dict of scalars for per-term logging (losses, MAE, uncertainty).
"""
import numpy as np
import torch
import torch.nn.functional as F

from utils.metrics import compute_sdf
from utils.global_descriptors import DESCRIPTOR_SPEC

_LOGVAR_MIN, _LOGVAR_MAX = -6.0, 6.0


def heteroscedastic_terms(mean, logvar, target, valid):
    """Per-descriptor heteroscedastic regression.

    mean/logvar/target: (B, n_fg, dim); valid: (B, n_fg) bool.
    Returns (loss, mae, uncertainty) scalars, averaged over valid (sample, class).
    loss = 0.5 * ( exp(-s)*(mu-y)^2 + s ),  s = clamp(logvar).
    """
    mean, logvar, target = mean.float(), logvar.float(), target.float()  # AMP-safe
    s = logvar.clamp(_LOGVAR_MIN, _LOGVAR_MAX)
    nll = 0.5 * (torch.exp(-s) * (mean - target) ** 2 + s)      # (B,n_fg,dim)
    per = nll.mean(dim=-1)                                       # (B,n_fg)
    mae = (mean - target).abs().mean(dim=-1)                    # (B,n_fg)
    std = torch.exp(0.5 * s).mean(dim=-1)                       # (B,n_fg)
    w = valid.float()
    denom = w.sum().clamp_min(1.0)
    return ((per * w).sum() / denom,
            (mae * w).sum() / denom,
            (std * w).sum() / denom)


def global_descriptor_loss(desc_pred, gt, valid, active, weights=None):
    """Aggregate heteroscedastic loss over active descriptors.

    desc_pred: dict name -> {'mean','logvar'} (B,n_fg,dim); gt: dict name -> (B,n_fg,dim);
    valid: (B,n_fg) bool (foreground present). fg_ratio is defined everywhere (empty
    mask -> ratio 0), so it uses all samples; the rest are gated by `valid`.
    """
    weights = weights or {}
    all_valid = torch.ones_like(valid)
    total = None
    logs = {}
    for name in active:
        gate = all_valid if name == 'fg_ratio' else valid
        loss, mae, unc = heteroscedastic_terms(
            desc_pred[name]['mean'], desc_pred[name]['logvar'], gt[name], gate)
        w = float(weights.get(name, 1.0))
        total = w * loss if total is None else total + w * loss
        logs[f'{name}_loss'] = loss.detach()
        logs[f'{name}_mae'] = mae.detach()
        logs[f'{name}_unc'] = unc.detach()
    n = max(1, len(active))
    total = total / n if total is not None else torch.zeros((), device=valid.device)
    return total, logs


def sdf_regression_loss(sdf_pred, labels):
    """MSE between the predicted signed-distance map (B,1,H,W, tanh) and the
    mask-derived normalised SDF (phase-2 compute_sdf).

    Robust to degenerate masks: compute_sdf divides by the distance range, which is
    zero for an all-foreground or all-background mask (-> NaN). We zero out any
    non-finite SDF values and drop those samples from the loss (the SDF is only
    well-defined where the mask has an actual boundary)."""
    with torch.no_grad():
        gt = compute_sdf(labels.detach().cpu().numpy(), tuple(sdf_pred[:, 0, ...].shape))
        gt = np.nan_to_num(gt, nan=0.0, posinf=0.0, neginf=0.0)
        gt = torch.from_numpy(gt).float().to(sdf_pred.device)
        fg = labels > 0
        valid = (fg.flatten(1).any(dim=1) & (~fg).flatten(1).any(dim=1)).float()  # (B,)
    per = ((sdf_pred[:, 0, ...].float() - gt) ** 2).flatten(1).mean(dim=1)          # (B,)
    return (per * valid).sum() / valid.sum().clamp_min(1.0)


def sdf_seg_consistency(sdf_pred, seg_logits):
    """Phase-2 dual-task consistency: sigmoid(-1500*sdf) -> foreground prob, tied to
    the seg logits. Binary formulation (used for the 2-class prep runs)."""
    if seg_logits.shape[1] != 2:
        return seg_logits.new_zeros(())
    dis_to_mask = torch.sigmoid(-1500.0 * sdf_pred)                 # (B,1,H,W)
    two = torch.cat((1 - dis_to_mask, dis_to_mask), dim=1)          # (B,2,H,W)
    return torch.mean((two - seg_logits) ** 2)


def segmentation_loss(seg_logits, labels, ce_loss, dice_loss):
    """Original TransUNet objective: 0.5*CE + 0.5*Dice."""
    l_ce = ce_loss(seg_logits, labels)
    l_dice = dice_loss(seg_logits, labels, softmax=True)
    return 0.5 * l_ce + 0.5 * l_dice, l_ce.detach(), l_dice.detach()


def aggregate_total_loss(parts, consistency_weight, consis_weight, lambda_global, lambda_trans):
    """L = L_seg + cw*consistency + consis_weight*sdf + lambda_g*global + lambda_t*transform."""
    total = (parts['seg']
             + consistency_weight * parts['consistency']
             + consis_weight * parts['sdf']
             + lambda_global * parts['global']
             + lambda_trans * parts['transform'])
    return total
