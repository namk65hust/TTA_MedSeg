"""Episodic adaptation with a frozen structural teacher and descriptor reliability gates."""
from copy import deepcopy

import torch
from torch import nn

from adapt.losses import selective_entropy, sdf_seg_corr, view_consistency
from adapt.normalization import configure_model
from utils.global_descriptors import compute_soft_descriptors, resolve_active
from utils.transform_consistency import AppearanceAugmentor


def flat_gradient(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([g.flatten() if g is not None else torch.zeros_like(p).flatten()
                      for p, g in zip(params, grads)])


class StructuralAdapter(nn.Module):
    """Adapt normalization affine parameters, starting from source weights at each scale."""

    def __init__(self, model, gate, *, affine_layers, is_rgb, lr, steps=5,
                 keep_bn_stats=False, num_aug=4, active=None, n_classes=2):
        super().__init__()
        self.teacher = deepcopy(model).eval().requires_grad_(False)
        self.student = model
        self.params = configure_model(model, affine_layers, keep_bn_stats)
        self.optimizer = torch.optim.Adam(self.params, lr=lr)
        self.source_state = deepcopy(self.student.state_dict())
        self.gate = gate
        self.active = resolve_active(active)
        self.n_classes = n_classes
        self.augment = AppearanceAugmentor(is_rgb=is_rgb)
        self.num_aug = num_aug
        self.steps = steps

    @torch.no_grad()
    def teacher_targets(self, image):
        views = [image] + [self.augment(image) for _ in range(self.num_aug)]
        predictions = [self.teacher(view, mode='descriptors') for view in views]
        targets = {}
        for name in self.active:
            means = torch.stack([pred[name]['mean'] for pred in predictions])
            logvars = torch.stack([pred[name]['logvar'] for pred in predictions]).clamp(-6, 6)
            targets[name] = {
                'mean': means.mean(0),
                'precision': (-logvars.mean(0)).exp(),
                'std': (0.5 * logvars).exp().mean(0),
                'instability': means.std(0) if len(views) > 1 else torch.zeros_like(means[0]),
            }
        return targets

    @torch.enable_grad()
    def reliability(self, views, targets):
        logits = self.student(views, mode='all')['seg']
        descriptors = compute_soft_descriptors(logits[:1], self.n_classes, self.active)
        reference = flat_gradient(selective_entropy(logits, 0.5)[0], self.params)
        if reference.norm().item() < 1e-8:
            reference = flat_gradient(view_consistency(logits), self.params)
        signals = {}
        for name, target in targets.items():
            diff = descriptors[name] - target['mean']
            gradient = flat_gradient((target['precision'] * diff.square()).mean(), self.params)
            cosine = gradient @ reference / (gradient.norm() * (reference.norm() + 1e-12) + 1e-12)
            signals[name] = {
                'uncertainty': target['std'].mean().item(),
                'instability': (target['instability'] / (target['mean'].abs() + 1e-6)).mean().item(),
                'disagreement': (diff.detach().abs() / (target['std'] + 1e-6)).mean().item(),
                'grad_norm': gradient.norm().item(),
                'grad_compat': cosine.item(),
            }
        return self.gate(signals)

    @torch.enable_grad()
    def update(self, views, targets, weights):
        out = self.student(views, mode='all')
        seg = out['seg']
        descriptors = compute_soft_descriptors(seg[:1], self.n_classes, self.active)
        structural = seg.new_zeros(())
        for name, target in targets.items():
            if weights[name] > 0:
                error = (descriptors[name] - target['mean']).square()
                structural = structural + weights[name] * (target['precision'] * error).mean()
        loss = selective_entropy(seg, 0.5)[0] + sdf_seg_corr(seg, out['sdf']) + structural + view_consistency(seg)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    @torch.no_grad()
    def forward(self, views):
        self.student.load_state_dict(self.source_state)
        self.optimizer.state.clear()
        initial = self.student(views, mode='seg')
        foreground = initial.softmax(1)[:, 1].mean().item()
        targets = self.teacher_targets(views[:1])
        weights = self.reliability(views, targets)
        if 0.005 <= foreground <= 0.995 and sum(weights.values()) / len(weights) >= 0.1:
            for _ in range(self.steps):
                self.update(views, targets, weights)
        return self.student(views, mode='seg')
