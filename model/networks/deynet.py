# coding=utf-8
"""DeY-Net on the TransUNet backbone.

Implements the Denoising Y-Net (DeY-Net) and the Noise2Void masking used by
DeTTA (Wen et al., "From Denoising Training to Test-Time Adaptation", WACV 2024,
https://github.com/WenRuxue/DeTTA), adapted to this repo's phase-1 TransUNet.

A DeY-Net keeps the phase-1 encoder + segmentation decoder unchanged and adds a
second, structurally-identical *denoising* decoder that shares the encoder (the
"Y" shape). Source training co-optimises `L_seg + w(t)*L_de`; at test time DeTTA
minimises only the self-supervised denoising loss `L_de` to adapt the encoder
norm layers (see adapt/detta_phase1_adapter.py).
"""
import torch
import torch.nn as nn

from .vit_seg_modeling import DecoderCup, SegmentationHead


class DeYTransUNet(nn.Module):
    """Y-shaped TransUNet.

    `base` is the stock phase-1 `VisionTransformer` (transformer encoder +
    `decoder` (DecoderCup) + `segmentation_head`). We add a parallel
    `denoise_decoder` (a fresh DecoderCup) + `denoise_head` (1x1-ish conv to the
    reconstructed image channels) that consume the SAME encoder output and skip
    features. forward returns `(seg_logits, recon)`; either branch can be skipped.
    """

    def __init__(self, base_vit, config, recon_channels=3):
        super().__init__()
        self.base = base_vit
        self.denoise_decoder = DecoderCup(config)
        self.denoise_head = SegmentationHead(
            in_channels=config['decoder_channels'][-1],
            out_channels=recon_channels,
            kernel_size=3,
        )

    @staticmethod
    def _to3(x):
        return x.repeat(1, 3, 1, 1) if x.size(1) == 1 else x

    def forward(self, x, want_seg=True, want_denoise=False):
        x = self._to3(x)
        enc, _attn_weights, features = self.base.transformer(x)
        seg = None
        recon = None
        if want_seg:
            seg = self.base.segmentation_head(self.base.decoder(enc, features))
        if want_denoise:
            recon = self.denoise_head(self.denoise_decoder(enc, features))
        return seg, recon


def n2v_mask(img, ratio=0.1, window=5):
    """Noise2Void blind-spot masking.

    Randomly pick `ratio` fraction of spatial locations; replace each with a
    random neighbour drawn from a (window x window) box around it. Returns the
    corrupted image `x_tilde` and a `(B,1,H,W)` mask marking the perturbed
    locations (the denoising loss is evaluated ONLY there, where the target is
    the original clean value). `img` is `(B,C,H,W)`; the same spatial mask is
    shared across channels.
    """
    B, C, H, W = img.shape
    device = img.device
    num = max(1, int(ratio * H * W))
    half = max(1, window // 2)
    corrupted = img.clone()
    mask = torch.zeros(B, 1, H, W, device=device)
    for b in range(B):
        ys = torch.randint(0, H, (num,), device=device)
        xs = torch.randint(0, W, (num,), device=device)
        dy = torch.randint(-half, half + 1, (num,), device=device)
        dx = torch.randint(-half, half + 1, (num,), device=device)
        nys = (ys + dy).clamp_(0, H - 1)
        nxs = (xs + dx).clamp_(0, W - 1)
        corrupted[b, :, ys, xs] = img[b, :, nys, nxs]
        mask[b, 0, ys, xs] = 1.0
    return corrupted, mask


def denoise_loss(recon, clean, mask, eps=1e-6):
    """N2V reconstruction MSE, averaged over masked pixels only.

    `recon`/`clean` are `(B,C,H,W)`, `mask` is `(B,1,H,W)` (broadcast over C)."""
    sq = (recon - clean) ** 2 * mask
    return sq.sum() / (mask.sum() * recon.size(1) + eps)
