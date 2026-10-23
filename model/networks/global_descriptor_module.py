"""Probabilistic Global Descriptor Module (GDM).

Consumes a pooled feature vector from the TransUNet bottleneck (the transformer
encoder output, pooled over tokens) — deliberately INDEPENDENT of the
segmentation decoder / seg logits — and predicts, for each foreground class and
each enabled descriptor, both a MEAN and a LOG-VARIANCE (aleatoric uncertainty,
Kendall & Gal). Means are squashed into valid ranges so they can be transformed
equivariantly by utils.global_descriptors.transform_descriptor_means.

Supports binary and multi-class segmentation (n_fg = n_classes - 1) and lets each
descriptor be enabled/disabled via `active`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from utils.global_descriptors import DESCRIPTOR_SPEC, resolve_active
except ImportError:  # pragma: no cover — support model/ on sys.path launches
    import os, sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
    from utils.global_descriptors import DESCRIPTOR_SPEC, resolve_active


def _constrain_mean(name, raw):
    """Squash raw head outputs into each descriptor's valid range.

    raw: (B, n_fg, base_dim). fg_ratio/centroid -> (0,1) via sigmoid; the moment
    variances mu20,mu02 and boundary_area -> >=0 via softplus; covariance mu11 raw.
    """
    if name in ('fg_ratio', 'centroid'):
        return torch.sigmoid(raw)
    if name == 'boundary_area':
        return F.softplus(raw)
    if name == 'moments2':
        mu20 = F.softplus(raw[..., 0])
        mu02 = F.softplus(raw[..., 1])
        mu11 = raw[..., 2]
        return torch.stack([mu20, mu02, mu11], dim=-1)
    return raw


class GlobalDescriptorModule(nn.Module):
    def __init__(self, in_dim, n_classes=2, active=None, trunk_dim=256, dropout=0.1):
        super().__init__()
        self.active = resolve_active(active)
        self.n_fg = max(1, n_classes - 1)
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, trunk_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(trunk_dim, trunk_dim),
            nn.GELU(),
        )
        self.mean_heads = nn.ModuleDict()
        self.logvar_heads = nn.ModuleDict()
        for name in self.active:
            out = DESCRIPTOR_SPEC[name]['base_dim'] * self.n_fg
            self.mean_heads[name] = nn.Linear(trunk_dim, out)
            self.logvar_heads[name] = nn.Linear(trunk_dim, out)

    def forward(self, feat):
        """feat: (B, in_dim) pooled bottleneck feature.

        Returns dict name -> {'mean': (B,n_fg,base_dim), 'logvar': (B,n_fg,base_dim)}.
        """
        B = feat.size(0)
        h = self.trunk(feat)
        out = {}
        for name in self.active:
            base_dim = DESCRIPTOR_SPEC[name]['base_dim']
            raw_mean = self.mean_heads[name](h).view(B, self.n_fg, base_dim)
            logvar = self.logvar_heads[name](h).view(B, self.n_fg, base_dim)
            out[name] = {'mean': _constrain_mean(name, raw_mean), 'logvar': logvar}
        return out

    @staticmethod
    def means_only(desc):
        """Extract just the means dict from a GDM output (for transform consistency)."""
        return {name: d['mean'] for name, d in desc.items()}
