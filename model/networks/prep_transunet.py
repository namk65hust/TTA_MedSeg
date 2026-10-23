"""PrepTransUNet — the preparation-phase model.

Original TransUNet (shared encoder + seg decoder + seg head, unchanged) augmented
with:
  * an SDF head (signed-distance regression, tanh), reading the same decoder
    feature map as the seg head — mirrors phase-2's dual_task head; and
  * a Global Descriptor Module (GDM) that reads the pooled transformer bottleneck
    (independent of the seg output) and predicts probabilistic global shape
    descriptors (mean + log-variance).

forward(x, mode):
  mode='all'         -> {'seg': (B,C,H,W), 'sdf': (B,1,H,W), 'descriptors': {...}}
  mode='seg'         -> seg logits tensor only (for validation / plain eval)
  mode='descriptors' -> descriptor dict only, skipping the decoder (fast path used
                        by the transform-consistency term)
"""
import torch
import torch.nn as nn

from .vit_seg_modeling import SegmentationHead
from .global_descriptor_module import GlobalDescriptorModule


class PrepTransUNet(nn.Module):
    def __init__(self, base_vit, config, n_classes=2, active_descriptors=None,
                 gdm_trunk_dim=256, gdm_dropout=0.1):
        super().__init__()
        self.base = base_vit                              # VisionTransformer
        self.sdf_head = SegmentationHead(
            in_channels=config['decoder_channels'][-1], out_channels=1, kernel_size=3)
        self.tanh = nn.Tanh()
        self.gdm = GlobalDescriptorModule(
            in_dim=config.hidden_size, n_classes=n_classes,
            active=active_descriptors, trunk_dim=gdm_trunk_dim, dropout=gdm_dropout)

    @staticmethod
    def _to3(x):
        return x.repeat(1, 3, 1, 1) if x.size(1) == 1 else x

    def _bottleneck(self, x):
        x = self._to3(x)
        enc, _attn, features = self.base.transformer(x)   # enc: (B, n_patch, hidden)
        return enc, features

    def forward(self, x, mode='all'):
        enc, features = self._bottleneck(x)
        if mode == 'descriptors':
            return self.gdm(enc.mean(dim=1))
        dec = self.base.decoder(enc, features)
        seg = self.base.segmentation_head(dec)
        if mode == 'seg':
            return seg
        sdf = self.tanh(self.sdf_head(dec))
        desc = self.gdm(enc.mean(dim=1))
        return {'seg': seg, 'sdf': sdf, 'descriptors': desc}


class SegOnly(nn.Module):
    """Thin wrapper so utils.validate.val_mode_seg* (which unpacks output[0] / a
    tensor) can evaluate the seg head of a PrepTransUNet."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x, mode='seg')
