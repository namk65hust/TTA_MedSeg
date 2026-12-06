"""DeTTA test-time adapter for the PHASE-1 DeY-TransUNet (denoising Y-Net)."""
import torch
import torch.nn as nn

from .common import copy_model_and_optimizer, load_model_and_optimizer

from model.networks.deynet import n2v_mask, denoise_loss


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
