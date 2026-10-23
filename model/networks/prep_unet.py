# coding=utf-8
"""PrepUNet — preparation-phase ResNet50-UNet.

The UNet counterpart of PrepTransUNet (model/networks/prep_transunet.py): the base
ResNet50-UNet (encoder + UNet decoder + seg head, unchanged) plus
  * an SDF head reading the decoder's final feature map (tanh signed-distance), and
  * a probabilistic Global Descriptor Module (GDM) reading the pooled encoder
    bottleneck (ResNet-50 layer4, 2048-d, global-avg-pooled) — independent of the
    segmentation output.
forward(x, mode) returns:
  'all'         -> {'seg': (B,C,H,W), 'sdf': (B,1,H,W), 'descriptors': {...}}
  'seg'         -> seg logits only (validation / no-adapt eval)
  'descriptors' -> GDM output only, skipping the decoder (transform-consistency path)
"""
import torch
import torch.nn as nn

from .global_descriptor_module import GlobalDescriptorModule


class PrepUNet(nn.Module):
    def __init__(self, base_unet, n_classes=2, active_descriptors=None,
                 gdm_trunk_dim=256, gdm_dropout=0.1, bottleneck_dim=2048, dec_ch=16):
        super().__init__()
        self.base = base_unet                                # ResNet50UNet
        self.sdf_head = nn.Conv2d(dec_ch, 1, kernel_size=3, padding=1)
        self.tanh = nn.Tanh()
        self.gdm = GlobalDescriptorModule(
            in_dim=bottleneck_dim, n_classes=n_classes,
            active=active_descriptors, trunk_dim=gdm_trunk_dim, dropout=gdm_dropout)

    @staticmethod
    def _to3(x):
        return x.repeat(1, 3, 1, 1) if x.size(1) == 1 else x

    def _encode(self, x):
        b = self.base
        e0 = b.stem(x)
        e1 = b.layer1(b.pool(e0))
        e2 = b.layer2(e1)
        e3 = b.layer3(e2)
        e4 = b.layer4(e3)
        return e0, e1, e2, e3, e4

    def forward(self, x, mode='all'):
        x = self._to3(x)
        e0, e1, e2, e3, e4 = self._encode(x)
        if mode == 'descriptors':
            return self.gdm(e4.mean(dim=(2, 3)))
        b = self.base
        d = b.d4(e4, e3)
        d = b.d3(d, e2)
        d = b.d2(d, e1)
        d = b.d1(d, e0)
        d = b.d0(d, None)                                    # (B, dec_ch, H, W)
        seg = b.head(d)
        if mode == 'seg':
            return seg
        sdf = self.tanh(self.sdf_head(d))
        desc = self.gdm(e4.mean(dim=(2, 3)))
        return {'seg': seg, 'sdf': sdf, 'descriptors': desc}


class SegOnly(nn.Module):
    """Wrapper so utils.validate.val_mode_seg* (which unpacks output[0] / a tensor)
    can evaluate the seg head of a PrepUNet."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x, mode='seg')
