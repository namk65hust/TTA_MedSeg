"""Shape-Dictionary test-time adapter (Liu et al., AAAI 2023, arXiv 2206.14467).

Dual-consistency regularized test-time update of a source-trained ShapeDictUNet.
Given a test image x, two perturbations are drawn (Gaussian input noise + dropout at
the bottleneck and last conv) and the model is updated to be consistent across them on
BOTH outputs:
    L = ||softmax(seg(x,eta')) - softmax(seg(x,eta))||^2        (segmentation consistency)
        + (1 - cos(alpha_hat(x,eta'), alpha_hat(x,eta)))        (shape-coefficient consistency)
Only feature-normalization (BatchNorm) affine params are updated. Paper native config:
online/continual (episodic=False), ONE gradient step, lr 1e-3. The standardized-suite
variant (episodic, 5 steps, lr 1e-5) is also supported for apples-to-apples comparison.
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


class ShapeDictPhase1Adapter(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=False, noise_std=0.1,
                 use_dropout=True, lambda_seg=1.0, lambda_coef=1.0):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = max(1, steps)
        self.episodic = episodic
        self.noise_std = noise_std
        self.use_dropout = use_dropout
        self.ls, self.lc = lambda_seg, lambda_coef
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    @torch.enable_grad()
    def _step(self, x):
        self.optimizer.zero_grad()
        seg1, c1 = self.model(x, noise_std=self.noise_std, dropout=self.use_dropout, return_coef=True)
        seg2, c2 = self.model(x, noise_std=self.noise_std, dropout=self.use_dropout, return_coef=True)
        l_seg = ((torch.softmax(seg1, dim=1) - torch.softmax(seg2, dim=1)) ** 2).mean()
        l_coef = (1.0 - F.cosine_similarity(c1, c2, dim=1, eps=1e-8)).mean()
        loss = self.ls * l_seg + self.lc * l_coef
        loss.backward()
        self.optimizer.step()

    def forward(self, x):
        if self.episodic:
            self.reset()
        for _ in range(self.steps):
            self._step(x)
        with torch.no_grad():                                  # clean (unperturbed) prediction
            return _seg(self.model(x, noise_std=0.0, dropout=False))

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)


def setup_tta(model, lr=1e-3, steps=1, episodic=False, trainable_affine_layers=None,
              keep_bn_stats=False, noise_std=0.1, use_dropout=True):
    """Adapt ShapeDictUNet norm affine by dual-consistency. Paper native: lr 1e-3, 1 step,
    online (episodic=False), BN affine, noise 0.1 + dropout 0.5."""
    norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types, keep_bn_stats=keep_bn_stats)
    params, _ = collect_params(model, norm_layer_types=norm_layer_types)
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    return ShapeDictPhase1Adapter(model, optimizer, steps=steps, episodic=episodic,
                                  noise_std=noise_std, use_dropout=use_dropout)
