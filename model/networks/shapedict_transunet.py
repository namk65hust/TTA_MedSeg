# coding=utf-8
"""ShapeDictTransUNet — TransUNet (R50+ViT-B_16) with an integrated shape dictionary.

The TransUNet counterpart of ShapeDictUNet (model/networks/shapedict_unet.py), for
the Shape-Dictionary SDG-TTA baseline (Liu et al., AAAI 2023, arXiv 2206.14467).

Wraps a stock VisionTransformer (vit_seg_modeling). A pre-learned shape dictionary D
(K templates, frozen buffer) + a regression branch off the pooled ViT bottleneck
predict per-image coefficients alpha_hat; the reference mask M = sum_j d_j alpha_hat_j
is fused with the decoder's full-res feature map before the (reused, pretrained)
segmentation head. The fusion conv is initialised to a near-identity pass-through of
the decoder feature with a zero weight on the M channel, so at warm-start the output
equals the phase-1 TransUNet's and the shape prior is incorporated gradually.

forward(x, noise_std, dropout, return_coef) mirrors ShapeDictUNet: input Gaussian
noise (perturbation eta) + dropout before the bottleneck AND before the last conv.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ShapeDictTransUNet(nn.Module):
    def __init__(self, base_vit, dictionary, n_classes=2, reg_hidden=256, drop_p=0.5):
        super().__init__()
        self.base = base_vit                                   # VisionTransformer (stock TransUNet)
        cfg = base_vit.config
        self.hidden = cfg.hidden_size
        dec_ch = cfg['decoder_channels'][-1]                   # last decoder feature width (16)
        D = torch.as_tensor(dictionary, dtype=torch.float32).reshape(dictionary.shape[0], -1)
        self.K = D.shape[0]
        self.dict_res = int(round(D.shape[1] ** 0.5))
        self.register_buffer('D', D)                           # (K, res*res) frozen shape templates
        self.drop_p = drop_p
        self.regress = nn.Sequential(
            nn.Linear(self.hidden, reg_hidden), nn.ReLU(inplace=True),
            nn.Dropout(0.1), nn.Linear(reg_hidden, self.K))
        self.refine = nn.Conv2d(dec_ch + 1, dec_ch, kernel_size=3, padding=1)
        self.refine_act = nn.ReLU(inplace=True)
        self.seg_head = base_vit.segmentation_head             # REUSE the pretrained seg head
        # near-identity init: pass the decoder feature through unchanged, zero the M channel,
        # so warm-start output == phase-1 output and the shape prior fades in.
        nn.init.zeros_(self.refine.weight); nn.init.zeros_(self.refine.bias)
        with torch.no_grad():
            for i in range(dec_ch):
                self.refine.weight[i, i, 1, 1] = 1.0

    @staticmethod
    def _to3(x):
        return x.repeat(1, 3, 1, 1) if x.size(1) == 1 else x

    def _reference_mask(self, coef, size):
        B, r = coef.size(0), self.dict_res
        M = (coef @ self.D).view(B, 1, r, r)
        if tuple(M.shape[-2:]) != tuple(size):
            M = F.interpolate(M, size=size, mode='bilinear', align_corners=False)
        return M

    def forward(self, x, noise_std=0.0, dropout=False, return_coef=False):
        x = self._to3(x)
        if noise_std and noise_std > 0:
            x = x + torch.randn_like(x) * noise_std
        enc, _attn, features = self.base.transformer(x)        # enc: (B, n_patch, hidden)
        coef = self.regress(enc.mean(dim=1))                   # (B, K)
        f = F.dropout(enc, self.drop_p, training=True) if dropout else enc   # perturb before bottleneck
        dec = self.base.decoder(f, features)                   # (B, dec_ch, H, W) full-res
        if dropout:
            dec = F.dropout2d(dec, self.drop_p, training=True)  # perturb before last conv
        M = self._reference_mask(coef, dec.shape[-2:])
        dec = self.refine_act(self.refine(torch.cat([dec, M], dim=1)))
        seg = self.seg_head(dec)
        return (seg, coef) if return_coef else seg
