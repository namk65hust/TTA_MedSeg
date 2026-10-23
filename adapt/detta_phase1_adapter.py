"""DeTTA test-time adapter for the PHASE-1 DeY-TransUNet (denoising Y-Net).

Baseline from Wen et al., "From Denoising Training to Test-Time Adaptation"
(WACV 2024), on this repo's phase-1 TransUNet. The model is a `DeYTransUNet`
(shared encoder + segmentation decoder + auxiliary Noise2Void denoising decoder;
see model/networks/deynet.py and train_deynet.py).

Per image (episodic): minimise ONLY the self-supervised denoising loss
`L(d(f(x_tilde)), x)` for a few steps to adapt the encoder norm affine params
(seg decoder stays frozen), then predict segmentation on K noise-corrupted
inputs and average (the paper's noise-corrupted-input test-time augmentation).

Repo-standard TTA knobs by default (lr 1e-4, 5 steps, LN+GN) so it is
apples-to-apples with the other phase-1 baselines. K (masked averaging) and the
N2V mask ratio are env-overridable (DETTA_K, DETTA_MASK_RATIO).
"""
import os

import torch
import torch.nn as nn

from adapt.adapter import (
    resolve_affine_layer_types, collect_params, configure_model,
    copy_model_and_optimizer, load_model_and_optimizer,
)

try:  # model/ and model/networks are on sys.path when launched via test_tta.py
    from networks.deynet import DeYTransUNet, n2v_mask, denoise_loss
except ImportError:  # pragma: no cover - fallback if only model/networks is on path
    from deynet import DeYTransUNet, n2v_mask, denoise_loss


@torch.enable_grad()
def forward_and_adapt(x, model, optimizer, mask_ratio, mask_window):
    """One denoising-adaptation step on the 6-view batch `x` (V,C,H,W)."""
    clean = model._to3(x)
    corrupted, mask = n2v_mask(clean, ratio=mask_ratio, window=mask_window)
    _seg, recon = model(corrupted, want_seg=False, want_denoise=True)
    loss = denoise_loss(recon, clean, mask)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return loss


class DeTTAPhase1Adapter(nn.Module):
    def __init__(self, model, optimizer, steps=5, episodic=True,
                 num_aug=2, mask_ratio=0.1, mask_window=5):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0
        self.episodic = episodic
        self.num_aug = max(1, num_aug)
        self.mask_ratio = mask_ratio
        self.mask_window = mask_window
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        for _ in range(self.steps):
            forward_and_adapt(x, self.model, self.optimizer, self.mask_ratio, self.mask_window)

        # Predict on K noise-corrupted inputs and average the seg logits.
        clean = self.model._to3(x)
        with torch.no_grad():
            seg_sum = None
            for _ in range(self.num_aug):
                corrupted, _mask = n2v_mask(clean, ratio=self.mask_ratio, window=self.mask_window)
                seg, _recon = self.model(corrupted, want_seg=True, want_denoise=False)
                seg_sum = seg if seg_sum is None else seg_sum + seg
            seg_avg = seg_sum / float(self.num_aug)
        return seg_avg

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)


def setup_tta(model, lr=1e-4, steps=5, episodic=True, trainable_affine_layers=None,
              num_aug=None, mask_ratio=None, mask_window=None,
              lambda_cls=None, lambda_mask=None, lambda_att=None, lambda_corr=None, lambda_dual=None):
    """Set up the phase-1 DeTTA wrapper. Adapts only the selected encoder norm
    affine params via the denoising loss. Extra lambda_* kwargs are accepted for
    signature-compatibility with the other adapters and ignored (DeTTA has a
    single self-supervised objective)."""
    num_aug = int(os.environ.get('DETTA_K', num_aug if num_aug is not None else 2))
    mask_ratio = float(os.environ.get('DETTA_MASK_RATIO', mask_ratio if mask_ratio is not None else 0.1))
    mask_window = int(os.environ.get('DETTA_MASK_WINDOW', mask_window if mask_window is not None else 5))

    norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types)
    params, _ = collect_params(model, norm_layer_types=norm_layer_types)
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    return DeTTAPhase1Adapter(model, optimizer, steps=steps, episodic=episodic,
                              num_aug=num_aug, mask_ratio=mask_ratio, mask_window=mask_window)
