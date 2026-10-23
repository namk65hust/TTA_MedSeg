"""Original SAR (Niu et al., ICLR 2023) for the PHASE-1 plain segmentation model.

Sharpness-Aware Reliable entropy minimization: (1) reliable-sample selection —
only samples whose prediction entropy is below a margin contribute; (2) a SAM
two-step update (perturb weights toward the local sharpness direction, then apply
the gradient computed at the perturbed weights) to seek a flat minimum. Updates
only the normalisation-layer affine params (target-batch BN stats, standard TTA).
No proposal/MT losses — unpacks the phase-1 model's single seg tensor (out[0] if a
tuple). Reuses the SAM optimizer and reliable-entropy helpers from sar_adapter.py.
"""
import torch
import torch.nn as nn

from adapt.sar_adapter import (
    SAM, resolve_affine_layer_types, collect_params, configure_model,
    copy_model_and_optimizer, load_model_and_optimizer,
    mask_entropy_per_sample, reliable_entropy_mean, update_ema,
)


def _seg(out):
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.enable_grad()
def forward_and_adapt_sar(x, model, optimizer, margin, ema):
    optimizer.zero_grad()

    # First forward at current weights: reliable entropy over per-sample mask entropy.
    preds = _seg(model(x))
    loss = reliable_entropy_mean(mask_entropy_per_sample(preds), margin)
    if loss is None:                       # no reliable (low-entropy) samples this step
        return preds, ema
    loss.backward()
    optimizer.first_step(zero_grad=True)   # perturb weights to the sharpness direction

    # Second forward at perturbed weights: SAR's final gradient is computed here.
    preds2 = _seg(model(x))
    loss2 = reliable_entropy_mean(mask_entropy_per_sample(preds2), margin)
    if loss2 is None:
        optimizer.second_step(zero_grad=True)
        return preds, ema
    if not torch.isnan(loss2.detach()):
        ema = update_ema(ema, loss2.detach().item())
    loss2.backward()
    optimizer.second_step(zero_grad=True)  # restore weights, apply perturbed-grad update
    return preds, ema


class SARPhase1Adapter(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=True, e_margin=0.5):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0
        self.episodic = episodic
        self.margin_e0 = e_margin
        self.ema = None
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        preds = None
        for _ in range(self.steps):
            preds, self.ema = forward_and_adapt_sar(x, self.model, self.optimizer, self.margin_e0, self.ema)
        return preds

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
        self.ema = None


def setup_tta(model, lr=1e-4, steps=1, episodic=True, trainable_affine_layers=None,
              keep_bn_stats=False, e_margin=0.5, batch_size=1,
              lambda_cls=None, lambda_mask=None, lambda_att=None, lambda_corr=None, lambda_dual=None):
    """Set up the phase-1 SAR wrapper (SAM + reliable entropy on norm affine params).
    Extra lambda_* kwargs are accepted for signature compatibility and ignored."""
    norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types, keep_bn_stats=keep_bn_stats)
    params, _ = collect_params(model, norm_layer_types=norm_layer_types)
    base_optimizer = torch.optim.SGD
    optimizer = SAM(params, base_optimizer, lr=lr, momentum=0.9)
    return SARPhase1Adapter(model, optimizer, steps=steps, episodic=episodic, e_margin=e_margin)
