"""Global shape descriptors: ground-truth extraction + geometric transform rules.

This module is the single source of truth for *what the descriptors are* and
*how they behave under geometric transforms*. Both the probabilistic descriptor
heads (model/networks/global_descriptor_module.py) and the transform-consistency
losses (utils/transform_consistency.py) import the spec from here.

Descriptors (all normalised w.r.t. image dimensions, so they live in scale-free
coordinates and are computed per foreground class):
  - fg_ratio      : foreground area / (H*W)                         dim 1, in (0,1)
  - centroid      : normalised centroid (cx, cy) in [0,1]^2         dim 2
  - moments2      : 2nd-order central moments [mu20, mu02, mu11]    dim 3
                    (normalised variances/covariance of the fg pixel distribution)
  - boundary_area : inner-boundary pixel count / area (dimensionless) dim 1

Geometric behaviour (`geo` field), on normalised coordinates u=(x,y) mapped by an
affine u' = A u + b:
  - 'area_invariant' : invariant under area-preserving maps (flips/rotations/resize);
                       NOT recoverable under crop (foreground can leave the frame).
  - 'point'          : centroid transforms as c' = A c + b.
  - 'cov'            : covariance matrix transforms as Sigma' = A Sigma A^T.
"""
from collections import OrderedDict

import torch
import torch.nn.functional as F

# Canonical descriptor registry. base_dim is per foreground class.
DESCRIPTOR_SPEC = OrderedDict([
    ('fg_ratio',      {'base_dim': 1, 'geo': 'area_invariant'}),
    ('centroid',      {'base_dim': 2, 'geo': 'point'}),
    ('moments2',      {'base_dim': 3, 'geo': 'cov'}),  # order: mu20, mu02, mu11
    ('boundary_area', {'base_dim': 1, 'geo': 'area_invariant'}),
])
ALL_DESCRIPTORS = list(DESCRIPTOR_SPEC.keys())


def resolve_active(active=None):
    """Normalise a list/comma-string of descriptor names into a validated list."""
    if active is None:
        return list(ALL_DESCRIPTORS)
    if isinstance(active, str):
        active = [a.strip() for a in active.split(',') if a.strip()]
    for a in active:
        if a not in DESCRIPTOR_SPEC:
            raise ValueError(f'Unknown descriptor {a!r}; choices: {ALL_DESCRIPTORS}')
    return [a for a in ALL_DESCRIPTORS if a in active]  # keep canonical order


def _erode(mask):
    """3x3 binary erosion via max-pool on the complement. mask: (B,1,H,W) in {0,1}."""
    return 1.0 - F.max_pool2d(1.0 - mask, kernel_size=3, stride=1, padding=1)


@torch.no_grad()
def compute_gt_descriptors(labels, n_classes, active=None, min_area=8):
    """Compute normalised ground-truth descriptors from integer segmentation masks.

    Args:
        labels: (B, H, W) long tensor of class indices.
        n_classes: number of segmentation classes (foreground classes = n_classes-1).
        active: list of active descriptor names (defaults to all).
        min_area: minimum foreground pixels for centroid/moments/boundary validity.

    Returns:
        gt: dict name -> (B, n_fg, base_dim) float tensor.
        valid: (B, n_fg) bool tensor — True where the class has foreground present
               (fg_ratio is meaningful everywhere; the other descriptors are only
               defined where valid).
    """
    active = resolve_active(active)
    B, H, W = labels.shape
    device = labels.device
    n_fg = max(1, n_classes - 1)

    # normalised pixel-centre coordinate grids in [0,1]
    xs = ((torch.arange(W, device=device).float() + 0.5) / W).view(1, 1, W)
    ys = ((torch.arange(H, device=device).float() + 0.5) / H).view(1, H, 1)

    gt = {name: torch.zeros(B, n_fg, DESCRIPTOR_SPEC[name]['base_dim'], device=device)
          for name in active}
    valid = torch.zeros(B, n_fg, dtype=torch.bool, device=device)

    for ci in range(n_fg):
        cls = ci + 1  # foreground class index (background = 0)
        m = (labels == cls).float()                      # (B,H,W)
        area = m.sum(dim=(1, 2))                          # (B,)
        present = area >= min_area
        valid[:, ci] = present
        eps = 1e-6
        area_safe = area.clamp_min(eps)

        if 'fg_ratio' in gt:
            gt['fg_ratio'][:, ci, 0] = area / float(H * W)

        # centroid (normalised)
        cx = (m * xs).sum(dim=(1, 2)) / area_safe
        cy = (m * ys).sum(dim=(1, 2)) / area_safe
        if 'centroid' in gt:
            gt['centroid'][:, ci, 0] = torch.where(present, cx, torch.full_like(cx, 0.5))
            gt['centroid'][:, ci, 1] = torch.where(present, cy, torch.full_like(cy, 0.5))

        if 'moments2' in gt:
            dx = xs - cx.view(B, 1, 1)
            dy = ys - cy.view(B, 1, 1)
            mu20 = (m * dx * dx).sum(dim=(1, 2)) / area_safe
            mu02 = (m * dy * dy).sum(dim=(1, 2)) / area_safe
            mu11 = (m * dx * dy).sum(dim=(1, 2)) / area_safe
            z = torch.zeros_like(mu20)
            gt['moments2'][:, ci, 0] = torch.where(present, mu20, z)
            gt['moments2'][:, ci, 1] = torch.where(present, mu02, z)
            gt['moments2'][:, ci, 2] = torch.where(present, mu11, z)

        if 'boundary_area' in gt:
            mm = m.unsqueeze(1)                           # (B,1,H,W)
            boundary = (mm - _erode(mm)).clamp(0.0, 1.0)
            bcount = boundary.sum(dim=(1, 2, 3))          # (B,)
            gt['boundary_area'][:, ci, 0] = torch.where(present, bcount / area_safe,
                                                        torch.zeros_like(bcount))

    return gt, valid


def compute_soft_descriptors(seg_logits, n_classes, active=None, eps=1e-6):
    """DIFFERENTIABLE global descriptors from the SOFT segmentation output.

    Mirrors compute_gt_descriptors' definitions and image-normalisation, but reads
    the softmax foreground probability p (gradients flow back into the segmentation
    branch) instead of a hard mask. Crucially the boundary uses the SAME 3x3 erosion
    formula (as a differentiable soft-min via max-pool), so the student values are in
    the same space as the frozen GDM teacher means and can be compared directly at
    test time. seg_logits: (B,C,H,W). Returns dict name -> (B, n_fg, base_dim).
    """
    active = resolve_active(active)
    B, C, H, W = seg_logits.shape
    device = seg_logits.device
    n_fg = max(1, n_classes - 1)
    prob = torch.softmax(seg_logits, dim=1)                       # (B,C,H,W)

    xs = ((torch.arange(W, device=device).float() + 0.5) / W).view(1, 1, W)
    ys = ((torch.arange(H, device=device).float() + 0.5) / H).view(1, H, 1)

    per_class = {name: [] for name in active}
    for ci in range(n_fg):
        cls = ci + 1 if C > 1 else 0
        p = prob[:, cls, :, :]                                    # (B,H,W) soft foreground
        area = p.sum(dim=(1, 2))
        area_safe = area.clamp_min(eps)
        cx = (p * xs).sum(dim=(1, 2)) / area_safe
        cy = (p * ys).sum(dim=(1, 2)) / area_safe
        if 'fg_ratio' in per_class:
            per_class['fg_ratio'].append((area / float(H * W)).unsqueeze(-1))
        if 'centroid' in per_class:
            per_class['centroid'].append(torch.stack([cx, cy], dim=-1))
        if 'moments2' in per_class:
            dx = xs - cx.view(B, 1, 1)
            dy = ys - cy.view(B, 1, 1)
            mu20 = (p * dx * dx).sum(dim=(1, 2)) / area_safe
            mu02 = (p * dy * dy).sum(dim=(1, 2)) / area_safe
            mu11 = (p * dx * dy).sum(dim=(1, 2)) / area_safe
            per_class['moments2'].append(torch.stack([mu20, mu02, mu11], dim=-1))
        if 'boundary_area' in per_class:
            pp = p.unsqueeze(1)                                   # (B,1,H,W)
            erode = 1.0 - F.max_pool2d(1.0 - pp, kernel_size=3, stride=1, padding=1)
            boundary = (pp - erode).clamp(0.0, 1.0)
            per_class['boundary_area'].append(
                (boundary.sum(dim=(1, 2, 3)) / area_safe).unsqueeze(-1))

    return {name: torch.stack(vals, dim=1) for name, vals in per_class.items()}


def transform_descriptor_means(means, A, b):
    """Apply a normalised-coordinate affine (u' = A u + b) to descriptor means.

    Args:
        means: dict name -> (B, n_fg, base_dim) predicted (constrained) means.
        A: (2,2) tensor. b: (2,) tensor. Both on the same device/dtype as means.

    Returns the equivariantly-transformed means. 'area_invariant' descriptors
    (fg_ratio, boundary_area) are returned unchanged — callers must only include
    them in the loss for area-preserving transforms (see transform_consistency).
    """
    out = {}
    for name, val in means.items():
        geo = DESCRIPTOR_SPEC[name]['geo']
        if geo == 'point':                                # centroid: c' = A c + b
            out[name] = torch.einsum('ij,bnj->bni', A, val) + b.view(1, 1, 2)
        elif geo == 'cov':                                # Sigma' = A Sigma A^T
            mu20, mu02, mu11 = val[..., 0], val[..., 1], val[..., 2]
            Sig = torch.stack([torch.stack([mu20, mu11], dim=-1),
                               torch.stack([mu11, mu02], dim=-1)], dim=-2)  # (B,n,2,2)
            Sig2 = torch.einsum('ij,bnjk,lk->bnil', A, Sig, A)
            out[name] = torch.stack([Sig2[..., 0, 0], Sig2[..., 1, 1], Sig2[..., 0, 1]], dim=-1)
        else:                                             # area_invariant
            out[name] = val
    return out
