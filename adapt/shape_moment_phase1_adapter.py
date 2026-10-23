"""Shape-moment test-time adapter for the PHASE-1 vanilla TransUNet (single seg head).

This is the paper's method in its native setting: a plain segmentation model adapted
at test time with the shape-guided entropy-minimization loss ONLY (no cls / correlation
heads exist on the phase-1 model). The phase-1 model returns a single mask-logits tensor,
so this adapter unpacks that (not the phase-2 5-tuple) and optimizes only the norm affine
params. Reuses the exact shape-moment segmentation loss from shape_moment_adapter.
"""
import torch
import torch.nn as nn

from adapt.adapter import (
    resolve_affine_layer_types, collect_params, configure_model,
    copy_model_and_optimizer, load_model_and_optimizer,
)
from adapt.shape_moment_adapter import _shape_segmentation_loss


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


def setup_tta(model, lr=0.0001, steps=1, episodic=True, trainable_affine_layers=None,
              keep_bn_stats=False,
              lambda_cls=None, lambda_mask=None, lambda_att=None, lambda_corr=None, lambda_dual=None):
    """Set up the phase-1 shape-moment TTA wrapper. (Extra lambda_* kwargs are accepted
    but ignored — phase-1 has only the segmentation head.)"""
    norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types, keep_bn_stats=keep_bn_stats)
    params, _ = collect_params(model, norm_layer_types=norm_layer_types)
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    return ShapeMomentPhase1Adapter(model, optimizer, steps=steps, episodic=episodic)
