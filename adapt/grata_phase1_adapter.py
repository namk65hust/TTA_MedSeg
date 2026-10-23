"""GraTa (Chen et al., AAAI 2025) for the PHASE-1 plain segmentation model.

"Gradient Alignment Improves Test-Time Adaptation for Medical Image Segmentation"
(https://github.com/Chen-Ziyang/GraTa). Faithful port to this repo's 2-class softmax
UNet, adapting BN affine only (+ target-batch BN stats), episodic.

Per image (mirrors custom_optimizers/grata.py step()):
  1. AUXILIARY grad: g_aux = d L_ent(theta) / d theta   (entropy of softmax preds).
  2. Virtual step:   theta' = theta - g_aux             (coefficient 1.0, not lr-scaled).
  3. PSEUDO grad:    g_pse = d L_con(theta') / d theta'  (consistency: strong-appearance
     prediction vs the mean of weak flip/rotation predictions, geometry-aligned).
  4. Dynamic lr:     eta = init_lr * 1/4 * (cos(g_pse, g_aux) + 1)^2.
  5. Restore theta (keep g_pse in .grad); Adam step with lr = eta along g_pse.
The implicit gradient alignment: updating along g_pse evaluated at the auxiliary-shifted
point theta' maximizes <g_pse, g_aux> (first-order Taylor), correcting the pseudo
direction toward the auxiliary one; the dynamic lr trusts steps where they agree.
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


def _entropy(logits):
    p = torch.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-8)).sum(1)          # (B,H,W)


def _soft_ce(logits, target_prob):
    """Soft cross-entropy between student logits and a soft target distribution (B,C,H,W)."""
    return -(target_prob * torch.log_softmax(logits, dim=1)).sum(1).mean()


def _weak_ops(x):
    """Geometry transforms with analytic inverses (identity + rot90 x3 + hflip).
    rot90 requires H==W (true per scale here); falls back to flips otherwise."""
    ops = [(lambda t: t, lambda t: t)]
    if x.shape[-1] == x.shape[-2]:
        for k in (1, 2, 3):
            ops.append((lambda t, k=k: torch.rot90(t, k, dims=(2, 3)),
                        lambda t, k=k: torch.rot90(t, -k, dims=(2, 3))))
    ops.append((lambda t: torch.flip(t, dims=(3,)), lambda t: torch.flip(t, dims=(3,))))
    return ops


@torch.no_grad()
def _strong_appearance(x):
    """Strong, geometry-preserving appearance/style perturbation (GraTa uses a style
    aug for the strong view; we use range-agnostic brightness/contrast/noise)."""
    b = x.shape[0]
    def u(lo, hi):
        return torch.empty(b, 1, 1, 1, device=x.device).uniform_(lo, hi)
    mn = x.amin(dim=(1, 2, 3), keepdim=True)
    mx = x.amax(dim=(1, 2, 3), keepdim=True)
    mean = x.mean(dim=(2, 3), keepdim=True)
    std = x.std(dim=(2, 3), keepdim=True) + 1e-6
    xs = x * u(0.6, 1.4)                          # brightness
    xs = (xs - mean) * u(0.6, 1.4) + mean         # contrast
    xs = xs + torch.randn_like(xs) * (0.1 * std)  # additive noise
    return torch.minimum(torch.maximum(xs, mn), mx)


def _consistency_loss(x, model, num_weak):
    # weak-augmented, geometry-inverted, averaged soft target (detached)
    with torch.no_grad():
        ops = _weak_ops(x)[:max(1, num_weak)]
        acc = None
        for fwd, inv in ops:
            p = torch.softmax(_seg(model(fwd(x))), dim=1)
            p = inv(p)
            acc = p if acc is None else acc + p
        target = (acc / len(ops)).detach()
    # strong-appearance prediction (same geometry) aligned to the weak target
    logits_strong = _seg(model(_strong_appearance(x)))
    return _soft_ce(logits_strong, target)


class GraTaPhase1Adapter(nn.Module):
    def __init__(self, model, optimizer, params, steps=1, episodic=True, init_lr=1e-4, num_weak=5):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.params = params
        self.steps = steps
        assert steps > 0
        self.episodic = episodic
        self.init_lr = init_lr
        self.num_weak = num_weak
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    @torch.enable_grad()
    def _step(self, x):
        # 1. auxiliary (entropy) gradient at theta
        self.optimizer.zero_grad()
        _entropy(_seg(self.model(x))).mean().backward()
        old_p, aux_g = [], []
        with torch.no_grad():
            for p in self.params:
                old_p.append(p.data.clone())
                g = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                aux_g.append(g)
                p.data.sub_(g)                        # theta' = theta - g_aux

        # 2. pseudo (consistency) gradient at theta'
        self.optimizer.zero_grad()
        _consistency_loss(x, self.model, self.num_weak).backward()

        # 3. cosine(g_pse@theta', g_aux)
        with torch.no_grad():
            inner = torch.zeros((), device=x.device)
            npse = torch.zeros((), device=x.device)
            naux = torch.zeros((), device=x.device)
            for p, ag in zip(self.params, aux_g):
                if p.grad is None:
                    continue
                inner += (ag * p.grad).sum()
                npse += (p.grad ** 2).sum()
                naux += (ag ** 2).sum()
            cosine = inner / (npse.sqrt() * naux.sqrt() + 1e-12)
            for p, op in zip(self.params, old_p):     # restore theta (grad stays = g_pse)
                p.data.copy_(op)

        # 4. dynamic lr + Adam step along g_pse
        lr = self.init_lr * 0.25 * (cosine + 1.0) ** 2
        for grp in self.optimizer.param_groups:
            grp['lr'] = float(lr)
        self.optimizer.step()
        self.optimizer.zero_grad()

    def forward(self, x):
        if self.episodic:
            self.reset()
        for _ in range(self.steps):
            self._step(x)
        with torch.no_grad():                          # post-adaptation prediction
            return _seg(self.model(x))

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)


def setup_tta(model, lr=1e-4, steps=1, episodic=True, trainable_affine_layers=None,
              keep_bn_stats=False, num_weak=5,
              lambda_cls=None, lambda_mask=None, lambda_att=None, lambda_corr=None, lambda_dual=None):
    """Set up the phase-1 GraTa wrapper. `lr` is GraTa's base/init lr (paper 1e-4); the
    effective per-image lr is scaled by the pseudo/auxiliary gradient cosine. Adapts norm
    affine params only. Extra lambda_* kwargs accepted for signature compatibility."""
    norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types, keep_bn_stats=keep_bn_stats)
    params, _ = collect_params(model, norm_layer_types=norm_layer_types)
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    return GraTaPhase1Adapter(model, optimizer, params, steps=steps, episodic=episodic,
                              init_lr=lr, num_weak=num_weak)
