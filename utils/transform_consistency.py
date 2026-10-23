"""Transformation-consistency for the global descriptors.

Two augmented views of the same image are produced and the model's global-descriptor
predictions on them are tied together:

  * APPEARANCE transforms (brightness, contrast, gamma, gaussian noise/blur, Fourier
    amplitude perturbation, stain jitter [RGB only], smooth intensity/bias field
    [modality-appropriate]) must leave the descriptors UNCHANGED -> invariance.
  * GEOMETRIC transforms (flip, transpose, 90/180/270 rotation, resize, resized-crop)
    move the shape, so we do NOT force equality: we apply the correct EQUIVARIANCE
    rule to the centroid and 2nd-order moments (see global_descriptors.transform_
    descriptor_means) and only enforce invariance for the truly area-invariant
    descriptors (fg_ratio, boundary_area). Crop is not area-preserving, so for crop
    only centroid+moments are tied and only when >=95% of the foreground is retained.

No target-domain labels are used; ground-truth masks enter only to gate validity
(which samples actually contain the foreground class).
"""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.global_descriptors import transform_descriptor_means, resolve_active


# --------------------------------------------------------------------------- #
# Appearance transforms (descriptor-invariant)                                #
# --------------------------------------------------------------------------- #
def _rand(a, b):
    return a + (b - a) * random.random()


def _minmax_norm(x):
    b = x.shape[0]
    flat = x.view(b, -1)
    lo = flat.min(dim=1).values.view(b, 1, 1, 1)
    hi = flat.max(dim=1).values.view(b, 1, 1, 1)
    return (x - lo) / (hi - lo + 1e-6), lo, hi


def _gaussian_kernel(sigma, device, dtype):
    ks = max(3, int(2 * round(3 * sigma) + 1))
    half = ks // 2
    xs = torch.arange(-half, half + 1, device=device, dtype=dtype)
    k1 = torch.exp(-(xs ** 2) / (2 * sigma ** 2))
    k1 = k1 / k1.sum()
    k2 = torch.outer(k1, k1)
    return k2.view(1, 1, ks, ks), half


class AppearanceAugmentor:
    """Randomly composes appearance perturbations. Fresh params each call, so two
    calls give two different views. Descriptor-invariant by construction."""

    def __init__(self, is_rgb=True, strength=1.0, p=0.5):
        self.is_rgb = is_rgb
        self.s = strength
        self.p = p

    def _maybe(self):
        return random.random() < self.p

    def __call__(self, x):
        s = self.s
        if self._maybe():                                    # brightness
            x = x + _rand(-0.15, 0.15) * s
        if self._maybe():                                    # contrast
            m = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - m) * (1.0 + _rand(-0.3, 0.3) * s) + m
        if self._maybe():                                    # gamma (on [0,1] view)
            xn, lo, hi = _minmax_norm(x)
            g = _rand(0.7, 1.5)
            x = xn.clamp(0, 1).pow(g) * (hi - lo) + lo
        if self._maybe():                                    # gaussian noise
            x = x + torch.randn_like(x) * (_rand(0.01, 0.06) * s)
        if self._maybe():                                    # gaussian blur
            k, pad = _gaussian_kernel(_rand(0.4, 1.4), x.device, x.dtype)
            c = x.shape[1]
            x = F.conv2d(x, k.expand(c, 1, -1, -1), padding=pad, groups=c)
        if self._maybe():                                    # Fourier amplitude perturbation
            x = self._fourier(x, s)
        if self.is_rgb and self._maybe():                    # stain jitter (RGB / H&E-ish)
            x = self._stain(x, s)
        if (not self.is_rgb) and self._maybe():              # smooth multiplicative bias field
            x = self._bias_field(x, s)
        return x

    def _fourier(self, x, s):
        # cuFFT rejects half precision at non-power-of-two sizes, so do the FFT in fp32.
        dtype = x.dtype
        xf = x.float()
        f = torch.fft.rfft2(xf, norm='ortho')
        amp, pha = f.abs(), f.angle()
        H, Wf = amp.shape[-2], amp.shape[-1]
        bh, bw = max(1, H // 8), max(1, Wf // 8)             # perturb low-freq band
        gain = 1.0 + _rand(-0.3, 0.3) * s
        amp[..., :bh, :bw] = amp[..., :bh, :bw] * gain
        f2 = torch.polar(amp, pha)
        out = torch.fft.irfft2(f2, s=(x.shape[-2], x.shape[-1]), norm='ortho')
        return out.to(dtype)

    def _stain(self, x, s):
        eye = torch.eye(3, device=x.device, dtype=x.dtype)
        M = eye + torch.randn(3, 3, device=x.device, dtype=x.dtype) * (0.08 * s)
        bias = torch.randn(3, 1, 1, device=x.device, dtype=x.dtype) * (0.05 * s)
        B, C, H, W = x.shape
        y = torch.einsum('ij,bjhw->bihw', M, x) + bias
        return y

    def _bias_field(self, x, s):
        B, C, H, W = x.shape
        low = torch.randn(B, 1, 4, 4, device=x.device, dtype=x.dtype) * (0.25 * s)
        field = 1.0 + F.interpolate(low, size=(H, W), mode='bicubic', align_corners=False)
        return x * field


# --------------------------------------------------------------------------- #
# Geometric transforms (descriptor-equivariant)                               #
# --------------------------------------------------------------------------- #
class GeoTransform:
    def __init__(self, name, image_fn, A, b, area_preserving, crop_box=None):
        self.name = name
        self.image_fn = image_fn
        self.A = A                      # (2,2) tensor, normalised-coord linear map
        self.b = b                      # (2,) tensor
        self.area_preserving = area_preserving
        self.crop_box = crop_box        # (r0,r1,c0,c1) pixel box for crop validity

    def apply_image(self, x):
        return self.image_fn(x)

    def to(self, device, dtype):
        self.A = self.A.to(device=device, dtype=dtype)
        self.b = self.b.to(device=device, dtype=dtype)
        return self


def _T(mat):
    return torch.tensor(mat, dtype=torch.float32)


def _flip_last(x):
    return torch.flip(x, [-1])


def _flip_h(x):
    return torch.flip(x, [-2])


def _make_geo(name, H, W):
    """Factory returning a sampled GeoTransform. (A,b) act on normalised coords
    u'=A u + b and were verified numerically against the image ops in the smoke test."""
    if name == 'identity':
        return GeoTransform(name, lambda x: x, _T([[1, 0], [0, 1]]), _T([0, 0]), True)
    if name == 'hflip':
        return GeoTransform(name, _flip_last, _T([[-1, 0], [0, 1]]), _T([1, 0]), True)
    if name == 'vflip':
        return GeoTransform(name, _flip_h, _T([[1, 0], [0, -1]]), _T([0, 1]), True)
    if name == 'transpose':
        return GeoTransform(name, lambda x: x.transpose(-2, -1), _T([[0, 1], [1, 0]]), _T([0, 0]), True)
    if name == 'rot90':
        return GeoTransform(name, lambda x: torch.rot90(x, 1, [-2, -1]), _T([[0, 1], [-1, 0]]), _T([0, 1]), True)
    if name == 'rot180':
        return GeoTransform(name, lambda x: torch.rot90(x, 2, [-2, -1]), _T([[-1, 0], [0, -1]]), _T([1, 1]), True)
    if name == 'rot270':
        return GeoTransform(name, lambda x: torch.rot90(x, 3, [-2, -1]), _T([[0, -1], [1, 0]]), _T([1, 0]), True)
    if name == 'resize':
        # isotropic zoom out-and-back within the frame -> normalised descriptors invariant
        scale = _rand(0.7, 1.3)

        def _resize(x):
            h2, w2 = max(8, int(H * scale)), max(8, int(W * scale))
            y = F.interpolate(x, size=(h2, w2), mode='bilinear', align_corners=False)
            return F.interpolate(y, size=(H, W), mode='bilinear', align_corners=False)
        return GeoTransform(name, _resize, _T([[1, 0], [0, 1]]), _T([0, 0]), True)
    if name == 'crop':
        # random resized crop: sub-box -> resize back to (H,W)
        cw = _rand(0.6, 0.95)
        ch = _rand(0.6, 0.95)
        x0 = _rand(0.0, 1.0 - cw)
        y0 = _rand(0.0, 1.0 - ch)
        c0, c1 = int(x0 * W), int((x0 + cw) * W)
        r0, r1 = int(y0 * H), int((y0 + ch) * H)
        c1 = max(c1, c0 + 1); r1 = max(r1, r0 + 1)

        def _crop(x):
            return F.interpolate(x[:, :, r0:r1, c0:c1], size=(H, W),
                                 mode='bilinear', align_corners=False)
        # u' = ((u_pix - offset)/size) in normalised coords
        wc, hc = (c1 - c0) / W, (r1 - r0) / H
        A = _T([[1.0 / wc, 0], [0, 1.0 / hc]])
        b = _T([-(c0 / W) / wc, -(r0 / H) / hc])
        return GeoTransform(name, _crop, A, b, False, crop_box=(r0, r1, c0, c1))
    raise ValueError(f'unknown geo transform {name}')


AREA_PRESERVING_GEOS = ['identity', 'hflip', 'vflip', 'transpose', 'rot90', 'rot180', 'rot270', 'resize']
DEFAULT_GEOS = AREA_PRESERVING_GEOS + ['crop']


# --------------------------------------------------------------------------- #
# Validity + loss                                                             #
# --------------------------------------------------------------------------- #
def _class_presence(labels, n_classes, min_area=8):
    """(B, n_fg) bool: foreground class present with >= min_area pixels."""
    n_fg = max(1, n_classes - 1)
    B = labels.shape[0]
    out = torch.zeros(B, n_fg, dtype=torch.bool, device=labels.device)
    for ci in range(n_fg):
        out[:, ci] = (labels == ci + 1).float().sum(dim=(1, 2)) >= min_area
    return out


def _crop_retained(labels, n_classes, box, min_frac=0.95, min_area=8):
    """(B, n_fg) bool: >= min_frac of the class foreground survives the crop box."""
    r0, r1, c0, c1 = box
    n_fg = max(1, n_classes - 1)
    B = labels.shape[0]
    out = torch.zeros(B, n_fg, dtype=torch.bool, device=labels.device)
    for ci in range(n_fg):
        m = (labels == ci + 1).float()
        tot = m.sum(dim=(1, 2))
        kept = m[:, r0:r1, c0:c1].sum(dim=(1, 2))
        out[:, ci] = (tot >= min_area) & (kept >= min_frac * tot.clamp_min(1e-6))
    return out


def _masked_smooth_l1(pred, target, valid):
    """pred/target: (B,n_fg,dim); valid: (B,n_fg) bool -> scalar."""
    pred, target = pred.float(), target.float()                 # AMP-safe
    per = F.smooth_l1_loss(pred, target, reduction='none', beta=0.05).mean(dim=-1)
    w = valid.float()
    return (per * w).sum() / w.sum().clamp_min(1.0)


class TransformConsistency:
    """Builds two views and returns (L_transform, per-descriptor log dict)."""

    def __init__(self, n_classes=2, active=None, is_rgb=True, geos=None,
                 appearance_strength=1.0, appearance_p=0.5, min_area=8):
        self.n_classes = n_classes
        self.active = resolve_active(active)
        self.geos = list(geos) if geos else list(DEFAULT_GEOS)
        self.aug = AppearanceAugmentor(is_rgb=is_rgb, strength=appearance_strength, p=appearance_p)
        self.min_area = min_area

    def _descriptor_means(self, model, x):
        from model.networks.global_descriptor_module import GlobalDescriptorModule
        return GlobalDescriptorModule.means_only(model(x, mode='descriptors'))

    def __call__(self, model, images, labels):
        H, W = images.shape[-2], images.shape[-1]
        geo = _make_geo(random.choice(self.geos), H, W).to(images.device, torch.float32)

        viewA = self.aug(images)                          # appearance only
        viewB = geo.apply_image(self.aug(images))         # appearance + geometry

        meansA = self._descriptor_means(model, viewA)
        meansB = self._descriptor_means(model, viewB)
        mappedA = transform_descriptor_means(meansA, geo.A, geo.b)

        if geo.area_preserving:
            keys = list(self.active)
            valid = _class_presence(labels, self.n_classes, self.min_area)
        else:  # crop: only point/cov descriptors, gated on retained foreground
            keys = [k for k in self.active if k in ('centroid', 'moments2')]
            valid = _crop_retained(labels, self.n_classes, geo.crop_box, min_area=self.min_area)

        logs = {}
        total = images.new_zeros(())
        n = 0
        for name in keys:
            l = _masked_smooth_l1(mappedA[name], meansB[name], valid)
            logs[f'trans_{name}'] = l.detach()
            total = total + l
            n += 1
        if n > 0:
            total = total / n
        logs['geo'] = geo.name
        return total, logs
