# coding=utf-8
"""DeY-Net on the ResNet50-UNet backbone (UNet counterpart of deynet.py).

Denoising Y-Net (DeY-Net) for DeTTA (Wen et al., "From Denoising Training to
Test-Time Adaptation", WACV 2024) on this repo's phase-1 ResNet50-UNet. Keeps the
phase-1 encoder + segmentation decoder + seg head unchanged and adds a parallel,
structurally-identical *denoising* decoder that shares the encoder (the "Y"
shape). Source training co-optimises `L_seg + w(t)*L_de`; at test time DeTTA
minimises only the self-supervised denoising loss `L_de` to adapt the encoder
norm affine params (see adapt/detta_phase1_adapter.py). The Noise2Void masking
`n2v_mask` and `denoise_loss` are backbone-agnostic and reused from deynet.py.
"""
import torch
import torch.nn as nn

from .unet import ResNet50UNet, _DecoderBlock
from .deynet import n2v_mask, denoise_loss  # noqa: F401  (re-exported for the adapter)


class DeYUNet(nn.Module):
    """Y-shaped ResNet50-UNet.

    `base` is the stock phase-1 `ResNet50UNet` (encoder + UNet decoder d4..d0 +
    `head`). We add a parallel denoising decoder (dd4..dd0, same channel plan as
    the seg decoder) + `denoise_head` (conv to the reconstructed image channels)
    that consume the SAME encoder features. forward returns `(seg, recon)`; either
    branch can be skipped.
    """

    def __init__(self, base_unet, recon_channels=3, dec_ch=16):
        super().__init__()
        self.base = base_unet                                # ResNet50UNet
        # Denoising decoder mirrors the seg decoder's channel plan exactly.
        self.dd4 = _DecoderBlock(2048, 1024, 256)            # e4 ->/16 + e3
        self.dd3 = _DecoderBlock(256, 512, 128)              # ->/8  + e2
        self.dd2 = _DecoderBlock(128, 256, 64)               # ->/4  + e1
        self.dd1 = _DecoderBlock(64, 64, 32)                 # ->/2  + e0
        self.dd0 = _DecoderBlock(32, 0, dec_ch)              # ->/1  (no skip)
        self.denoise_head = nn.Conv2d(dec_ch, recon_channels, kernel_size=3, padding=1)

    @staticmethod
    def _to3(x):
        return x.repeat(1, 3, 1, 1) if x.size(1) == 1 else x

    def _encode(self, x):
        b = self.base
        e0 = b.stem(x)                 # 64,   /2
        e1 = b.layer1(b.pool(e0))      # 256,  /4
        e2 = b.layer2(e1)              # 512,  /8
        e3 = b.layer3(e2)              # 1024, /16
        e4 = b.layer4(e3)              # 2048, /32
        return e0, e1, e2, e3, e4

    def forward(self, x, want_seg=True, want_denoise=False):
        x = self._to3(x)
        e0, e1, e2, e3, e4 = self._encode(x)
        seg = None
        recon = None
        if want_seg:
            b = self.base
            d = b.d4(e4, e3)
            d = b.d3(d, e2)
            d = b.d2(d, e1)
            d = b.d1(d, e0)
            d = b.d0(d, None)
            seg = b.head(d)
        if want_denoise:
            dd = self.dd4(e4, e3)
            dd = self.dd3(dd, e2)
            dd = self.dd2(dd, e1)
            dd = self.dd1(dd, e0)
            dd = self.dd0(dd, None)
            recon = self.denoise_head(dd)
        return seg, recon
