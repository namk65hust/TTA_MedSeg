"""Original TENT (Wang et al., ICLR 2021) for the PHASE-1 plain segmentation model.

Vanilla Tent: minimise the Shannon entropy of the softmax segmentation prediction,
updating only the normalisation-layer affine params (and, for BatchNorm, using
target-batch statistics — the standard Tent configuration). No proposal/MT losses:
the phase-1 model returns a single mask-logits tensor (or a tuple whose first
element is it), so this adapter unpacks out[0]. Works for both the phase-1
TransUNet and the ResNet50-UNet (--arch unet).
"""
import torch
import torch.nn as nn

from adapt.adapter import (
    resolve_affine_layer_types, collect_params, configure_model,
    copy_model_and_optimizer, load_model_and_optimizer,
)


def softmax_entropy(x):
    """Per-pixel Shannon entropy of the class softmax; x is (B,C,H,W)."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


@torch.enable_grad()
def forward_and_adapt(x, model, optimizer):
    out = model(x)
    preds = out[0] if isinstance(out, (tuple, list)) else out   # phase-1 = single seg tensor
    loss = softmax_entropy(preds).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return preds


class TentPhase1Adapter(nn.Module):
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
        preds = None
        for _ in range(self.steps):
            preds = forward_and_adapt(x, self.model, self.optimizer)
        return preds

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)


def setup_tta(model, lr=1e-4, steps=1, episodic=True, trainable_affine_layers=None,
              keep_bn_stats=False,
              lambda_cls=None, lambda_mask=None, lambda_att=None, lambda_corr=None, lambda_dual=None):
    """Set up the phase-1 Tent wrapper. Adapts only the selected norm affine params
    via entropy minimization. Extra lambda_* kwargs are accepted for signature
    compatibility and ignored (vanilla Tent has a single objective)."""
    norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types, keep_bn_stats=keep_bn_stats)
    params, _ = collect_params(model, norm_layer_types=norm_layer_types)
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    return TentPhase1Adapter(model, optimizer, steps=steps, episodic=episodic)
