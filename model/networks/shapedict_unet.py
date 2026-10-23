# coding=utf-8
"""ShapeDictUNet — ResNet50-UNet with an integrated shape dictionary.

Implements the segmentation backbone of Liu et al., "Single-domain Generalization
in Medical Image Segmentation via Test-time Adaptation from Shape Dictionary"
(AAAI 2023, arXiv 2206.14467) on top of the repo's ResNet50UNet.

A pre-learned shape dictionary D (K templates, learned offline from source masks by
online dictionary learning) is stored as a frozen buffer. A regression branch reads
the pooled encoder bottleneck and predicts the shape coefficients alpha_hat; the
reference mask M = sum_j d_j * alpha_hat_j is concatenated with the decoder's LAST
full-resolution feature map (no downsampling of the shape prior, as in the paper)
and refined into the final segmentation.

forward(x, noise_std, dropout, return_coef):
  * noise_std>0  -> add Gaussian input noise (test-time perturbation eta)
  * dropout=True -> dropout2d(0.5) before the bottleneck AND before the last conv
                    (the two perturbation sites from the paper)
  * return_coef  -> also return alpha_hat (B,K) for the coefficient-consistency loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import _ConvBNReLU


class ShapeDictUNet(nn.Module):
    def __init__(self, base_unet, dictionary, n_classes=2, reg_hidden=256,
                 drop_p=0.5, bottleneck_dim=2048, dec_ch=16):
        super().__init__()
        self.base = base_unet                                  # ResNet50UNet (encoder+decoder)
        D = torch.as_tensor(dictionary, dtype=torch.float32).reshape(dictionary.shape[0], -1)
        self.K = D.shape[0]
        self.dict_res = int(round(D.shape[1] ** 0.5))
        self.register_buffer('D', D)                           # (K, res*res) frozen shape templates
        self.drop_p = drop_p
        self.regress = nn.Sequential(                          # bottleneck feat -> shape coeffs
            nn.Linear(bottleneck_dim, reg_hidden), nn.ReLU(inplace=True),
            nn.Dropout(0.1), nn.Linear(reg_hidden, self.K))
        self.refine = _ConvBNReLU(dec_ch + 1, dec_ch)          # fuse reference mask + decoder feat
        self.seg_head = nn.Conv2d(dec_ch, n_classes, kernel_size=1)

    @staticmethod
    def _to3(x):
        return x.repeat(1, 3, 1, 1) if x.size(1) == 1 else x

    def _reference_mask(self, coef, size):
        """M = sum_j d_j * coef_j, reshaped to (B,1,res,res) then resized to `size`."""
        B, r = coef.size(0), self.dict_res
        M = (coef @ self.D).view(B, 1, r, r)
        if tuple(M.shape[-2:]) != tuple(size):
            M = F.interpolate(M, size=size, mode='bilinear', align_corners=False)
        return M

    def forward(self, x, noise_std=0.0, dropout=False, return_coef=False):
        x = self._to3(x)
        if noise_std and noise_std > 0:
            x = x + torch.randn_like(x) * noise_std
        b = self.base
        e0 = b.stem(x)
        e1 = b.layer1(b.pool(e0))
        e2 = b.layer2(e1)
        e3 = b.layer3(e2)
        e4 = b.layer4(e3)
        coef = self.regress(e4.mean(dim=(2, 3)))               # (B, K) shape coefficients
        f = F.dropout2d(e4, self.drop_p, training=True) if dropout else e4   # perturbation before bottleneck
        d = b.d4(f, e3)
        d = b.d3(d, e2)
        d = b.d2(d, e1)
        d = b.d1(d, e0)
        d = b.d0(d, None)                                      # (B, dec_ch, H, W) full-res feature
        if dropout:
            d = F.dropout2d(d, self.drop_p, training=True)     # perturbation before last conv
        M = self._reference_mask(coef, d.shape[-2:])
        d = self.refine(torch.cat([d, M], dim=1))              # fuse shape prior, refine
        seg = self.seg_head(d)
        return (seg, coef) if return_coef else seg
