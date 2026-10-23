"""Original EATA (Niu et al., ICML 2022) for the PHASE-1 plain segmentation model.

Efficient Anti-forgetting Test-time Adaptation: entropy minimization on samples
that pass (1) a RELIABILITY filter (per-sample prediction entropy below a margin)
and (2) a REDUNDANCY filter (low cosine similarity of the prediction embedding to a
moving average of previously-selected predictions), with EATA's per-sample entropy
reweighting `1/exp(H - E0)`. Updates only the norm-layer affine params; unpacks the
plain seg tensor (out[0] if a tuple). The anti-forgetting Fisher/EWC term is omitted
(it needs a source Fisher pass); the reliable+non-redundant selection and reweighted
entropy are EATA's core. For segmentation the redundancy embedding is the flattened
8x8-pooled foreground-probability map (the seg analogue of EATA's class-prob vector).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from adapt.adapter import (
    resolve_affine_layer_types, collect_params, configure_model,
    copy_model_and_optimizer, load_model_and_optimizer,
)


def _seg(out):
    return out[0] if isinstance(out, (tuple, list)) else out


def _mask_entropy_per_sample(preds):
    p = torch.softmax(preds, dim=1)
    ent = -(p * torch.log(p + 1e-8)).sum(1)          # (B,H,W)
    return ent.flatten(1).mean(1)                     # (B,)


def _fg_embedding(preds, size=8):
    fg = torch.softmax(preds, dim=1)[:, 1:2]          # (B,1,H,W)
    return F.adaptive_avg_pool2d(fg, size).flatten(1)  # (B, size*size)


def _update_probs(cur, new):
    if new.size(0) == 0:
        return cur
    m = new.mean(0)
    if cur is None:
        return m
    with torch.no_grad():
        return 0.9 * cur + 0.1 * m


@torch.enable_grad()
def forward_and_adapt_eata(x, model, optimizer, e_margin, d_margin, cur_probs):
    preds = _seg(model(x))
    ent = _mask_entropy_per_sample(preds)
    reliable = torch.where(ent < e_margin)[0]                 # (1) reliability
    if reliable.numel() == 0:
        optimizer.zero_grad()
        return preds, cur_probs

    emb = _fg_embedding(preds)[reliable]
    if cur_probs is not None:                                 # (2) redundancy
        cos = F.cosine_similarity(cur_probs.unsqueeze(0), emb, dim=1)
        keep = torch.where(cos.abs() < d_margin)[0]
        sel = reliable[keep]
        sel_emb = emb[keep]
    else:
        sel = reliable
        sel_emb = emb
    cur_probs = _update_probs(cur_probs, sel_emb.detach())
    if sel.numel() == 0:
        optimizer.zero_grad()
        return preds, cur_probs

    ent_sel = _mask_entropy_per_sample(preds[sel])
    coeff = 1.0 / torch.exp(ent_sel.detach() - e_margin)      # EATA reweight
    loss = ent_sel.mul(coeff).mean(0)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return preds, cur_probs


class EATAPhase1Adapter(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=True, e_margin=0.5, d_margin=0.05):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0
        self.episodic = episodic
        self.e_margin = e_margin
        self.d_margin = d_margin
        self.cur_probs = None
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        preds = None
        for _ in range(self.steps):
            preds, self.cur_probs = forward_and_adapt_eata(
                x, self.model, self.optimizer, self.e_margin, self.d_margin, self.cur_probs)
        return preds

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
        self.cur_probs = None


def setup_tta(model, lr=1e-4, steps=1, episodic=True, trainable_affine_layers=None,
              keep_bn_stats=False, e_margin=0.5, d_margin=0.05,
              lambda_cls=None, lambda_mask=None, lambda_att=None, lambda_corr=None, lambda_dual=None):
    """Set up the phase-1 EATA wrapper (reliable+non-redundant entropy min on norm
    affine params). Extra lambda_* kwargs are accepted for signature compatibility."""
    norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types, keep_bn_stats=keep_bn_stats)
    params, _ = collect_params(model, norm_layer_types=norm_layer_types)
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    return EATAPhase1Adapter(model, optimizer, steps=steps, episodic=episodic,
                             e_margin=e_margin, d_margin=d_margin)
