"""Shape-moment test-time adapter for the PHASE-1 vanilla TransUNet (single seg head)."""
import torch
import torch.nn as nn

from .common import copy_model_and_optimizer, load_model_and_optimizer
import os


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



@torch.enable_grad()
def forward_and_adapt(x, model, optimizer):
    out = model(x)
    preds = out[0] if isinstance(out, (tuple, list)) else out   # phase-1 = single seg tensor
    seg_loss = _shape_segmentation_loss(preds)                   # shape-moment seg loss only
    seg_loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return preds


class ShapeMomentPhase1Adapter(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=True):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0
        self.episodic = episodic
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        for _ in range(self.steps):
            preds = forward_and_adapt(x, self.model, self.optimizer)
        return preds

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
