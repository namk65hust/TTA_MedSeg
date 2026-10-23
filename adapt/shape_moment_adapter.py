"""Shape-moment test-time adapter.

Segmentation loss follows the idea of Bateson et al., "Test-Time Adaptation with
Shape Moments for Image Segmentation" (MICCAI 2022): a shape-guided entropy
minimization =
    weighted Shannon entropy
  + KL( predicted class-ratio (0th shape moment) || source class-ratio prior )
  + lambda * quadratic penalty on a higher shape moment (2nd-order spread) vs prior
Only the normalization affine params are updated. Because this repo's TTA batch is
6 flip/rot views of one image, we use FLIP/ROTATION-INVARIANT moments:
  - class-ratio  R(s) = mean(s)                       (0th moment / area, invariant)
  - spread       D(s) = sqrt((mu_bar20 + mu_bar02)/mu00)   (trace of 2nd central moment; rotation-invariant)
Source priors (R_bar, D_bar) are passed via env vars SHAPE_R / SHAPE_D
(precomputed from the source masks; see scratchpad/build_shape_prior.py).

Total adapter loss (the 3 losses requested):
    lambda_mask * segloss(shape-moment) + lambda_cls * cls_entropy + lambda_corr * correlation
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from adapt.adapter import (
    resolve_affine_layer_types, collect_params, configure_model,
    copy_model_and_optimizer, load_model_and_optimizer, softmax_entropy,
)


def _shape_segmentation_loss(preds):
    """Shape-guided entropy minimization on the segmentation prediction."""
    eps = 1e-6
    R_bar = float(os.environ.get("SHAPE_R", "0.2"))          # source class-ratio prior
    D_bar = float(os.environ.get("SHAPE_D", "0.2"))          # source spread prior (normalized)
    lam_shape = float(os.environ.get("SHAPE_LAMBDA", "1e-4"))  # paper's higher-moment weight
    R_bar = min(max(R_bar, eps), 1 - eps)

    p = torch.softmax(preds, dim=1)[:, 1, ...]               # (V, H, W) soft foreground
    V, H, W = p.shape

    # (1) weighted Shannon entropy: nu_fg = 1-R_bar (upweight the rarer class), nu_bg = R_bar
    loss_ent = -((1.0 - R_bar) * p * torch.log(p + eps)
                 + R_bar * (1.0 - p) * torch.log(1.0 - p + eps)).mean()

    # (2) class-ratio (0th moment) KL to prior, per view (Bernoulli KL)
    R = p.mean(dim=(1, 2)).clamp(eps, 1 - eps)               # (V,)
    loss_kl = (R * torch.log(R / R_bar) + (1 - R) * torch.log((1 - R) / (1 - R_bar))).mean()

    # (3) 2nd-order shape moment (rotation-invariant spread) with +/-10% tolerance band
    u = torch.linspace(0, 1, W, device=p.device).view(1, 1, W)
    v = torch.linspace(0, 1, H, device=p.device).view(1, H, 1)
    A = p.sum(dim=(1, 2)) + eps                              # (V,) area (0th raw moment)
    cu = (p * u).sum(dim=(1, 2)) / A
    cv = (p * v).sum(dim=(1, 2)) / A
    mu20 = (p * (u - cu.view(V, 1, 1)) ** 2).sum(dim=(1, 2))
    mu02 = (p * (v - cv.view(V, 1, 1)) ** 2).sum(dim=(1, 2))
    D = torch.sqrt((mu20 + mu02) / A + eps)                  # (V,) normalized spread
    excess = torch.clamp((D - D_bar).abs() - 0.1 * D_bar, min=0.0)
    loss_shape = (excess ** 2).mean()

    return loss_ent + loss_kl + lam_shape * loss_shape


def _cls_entropy_loss(cls_logits):
    """Confidence-filtered classification entropy minimization (as in tent)."""
    entropy = softmax_entropy(cls_logits)                    # (V,)
    ent_mask = (entropy < 0.5).detach()
    return (entropy * ent_mask).sum() / (ent_mask.sum() + 1e-8)


def _correlation_loss(preds, att_maps):
    """Attention <-> foreground correlation (as in tent), weighted by CORR_FG_WEIGHT."""
    preds_softmax = torch.softmax(preds, dim=1)
    last_att = att_maps[-1]
    att_cls = torch.mean(last_att, 1)[:, 0, 1:]
    att_probs = att_cls / (att_cls.sum(dim=1, keepdim=True) + 1e-8)
    preds_fg = preds_softmax[:, 1, ...].unsqueeze(1)
    preds_resize = F.interpolate(preds_fg, size=(14, 14), mode='bilinear').squeeze(1).view(preds.shape[0], -1)
    fg = (att_probs * preds_resize).sum(dim=1)
    bg = (att_probs * (1 - preds_resize)).sum(dim=1)
    w = float(os.environ.get("CORR_FG_WEIGHT", "0.5"))
    return -(w * fg.mean(0) + (1 - w) * bg.mean(0))


@torch.enable_grad()
def forward_and_adapt(x, model, optimizer, lambda_cls=1.0, lambda_mask=1.0,
                      lambda_att=0.0, lambda_corr=1.0, lambda_dual=0.0):
    preds, dt_preds, cls_logits, att_maps, ds_mask_logits = model(x)

    seg_loss = _shape_segmentation_loss(preds)               # shape-moment segmentation loss
    cls_loss = _cls_entropy_loss(cls_logits)
    corr_loss = _correlation_loss(preds, att_maps)

    loss = lambda_mask * seg_loss + lambda_cls * cls_loss + lambda_corr * corr_loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return preds, dt_preds, cls_logits, att_maps, ds_mask_logits


class ShapeMomentAdapter(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=False,
                 lambda_cls=1.0, lambda_mask=1.0, lambda_att=0.0, lambda_corr=1.0, lambda_dual=0.0):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0
        self.episodic = episodic
        self.lambda_cls, self.lambda_mask = lambda_cls, lambda_mask
        self.lambda_att, self.lambda_corr, self.lambda_dual = lambda_att, lambda_corr, lambda_dual
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        for _ in range(self.steps):
            out = forward_and_adapt(
                x, self.model, self.optimizer,
                self.lambda_cls, self.lambda_mask, self.lambda_att, self.lambda_corr, self.lambda_dual,
            )
        return out

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)


def setup_tta(model, lr=0.001, steps=1, episodic=False,
              lambda_cls=1.0, lambda_mask=1.0, lambda_att=0.0, lambda_corr=1.0, lambda_dual=0.0,
              trainable_affine_layers=None):
    norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types)
    params, _ = collect_params(model, norm_layer_types=norm_layer_types)
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    return ShapeMomentAdapter(model, optimizer, steps=steps, episodic=episodic,
                              lambda_cls=lambda_cls, lambda_mask=lambda_mask,
                              lambda_att=lambda_att, lambda_corr=lambda_corr, lambda_dual=lambda_dual)
