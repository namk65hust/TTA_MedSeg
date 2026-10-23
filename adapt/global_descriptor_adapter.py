"""global_descriptor_adaptor — test-time adaptation guided by the prepared model's
probabilistic Global Descriptor heads.

Loads a prepared PrepTransUNet (segmentation + SDF head + Global Descriptor Module,
GDM). The GDM is FROZEN and used as a teacher: for each unlabeled target image it
predicts the target structure's global shape descriptors (means) together with their
aleatoric uncertainties (log-variances). We compute the SAME descriptors
differentiably from the soft segmentation output and pull them toward the (detached)
teacher means, weighted by the teacher precision (uncertainty-weighted consistency).

Total objective (each term individually toggleable / weightable):
    L_TTA = lambda_ent  * L_entropy      (selective, confident-pixel entropy min)
          + lambda_corr * corr(seg, sdf) (SDF transformed back to a foreground map, tied to seg)
          + lambda_g    * L_global       (uncertainty-weighted descriptor consistency)
          + lambda_view * L_view         (augmentation-view consistency across the 6 flip/rot views)
          + lambda_anchor * L_anchor     (optional L2 to the source affine params)

All teacher signals (GDM means/logvars, the view consensus, the source weights) are
DETACHED. Only lightweight parameters update — the configurable normalization affine
params (LN/GN/BN), EXCLUDING the frozen GDM. A no-update rule skips samples whose
global guidance is invalid (degenerate foreground) or unreliable (teacher uncertainty
above a threshold). Supports episodic (reset per sample) and continual adaptation, and
the modes source_only / entropy_only / global_only / full. No target labels are used.
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from adapt.adapter import (
    resolve_affine_layer_types, configure_model,
    copy_model_and_optimizer, load_model_and_optimizer,
)

try:  # model/ and model/networks are on sys.path when launched via test_tta.py
    from utils.global_descriptors import compute_soft_descriptors, resolve_active
except ImportError:  # pragma: no cover
    import os, sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from utils.global_descriptors import compute_soft_descriptors, resolve_active

_LOGVAR_MIN, _LOGVAR_MAX = -6.0, 6.0


# --------------------------------------------------------------------------- #
# parameter selection: norm affine, EXCLUDING the frozen GDM                  #
# --------------------------------------------------------------------------- #
def collect_norm_params_excl(model, norm_types, exclude='gdm'):
    params, names = [], []
    for nm, m in model.named_modules():
        if exclude in nm.split('.'):                 # skip the frozen global-descriptor module
            continue
        if isinstance(m, norm_types):
            for pn, p in m.named_parameters(recurse=False):
                if pn in ('weight', 'bias'):
                    params.append(p)
                    names.append(f'{nm}.{pn}')
    return params, names


# --------------------------------------------------------------------------- #
# loss terms                                                                  #
# --------------------------------------------------------------------------- #
def selective_entropy(seg_logits, thresh):
    """Confident-pixel (entropy < thresh) entropy minimization. Returns (loss, ratio)."""
    prob = torch.softmax(seg_logits, dim=1)
    ent = -(prob * torch.log(prob + 1e-8)).sum(dim=1)            # (B,H,W)
    mask = (ent < thresh).detach()
    ratio = mask.float().mean()
    loss = (ent * mask).sum() / (mask.sum() + 1e-8)
    return loss, ratio


def sdf_seg_corr(seg_logits, sdf):
    """Transform the SDF back to a foreground map (sigmoid(-1500*sdf)) and tie it to
    the softmax segmentation (phase-2 dual-task consistency)."""
    if seg_logits.shape[1] != 2:
        return seg_logits.new_zeros(())
    dis_to_mask = torch.sigmoid(-1500.0 * sdf)                   # (B,1,H,W)
    two = torch.cat((1 - dis_to_mask, dis_to_mask), dim=1)
    return torch.mean((two - torch.softmax(seg_logits, dim=1)) ** 2)


def global_consistency(student, tmean, tlogvar, active):
    """Uncertainty-weighted consistency between student soft-descriptors and the
    (detached) teacher means; precision = exp(-logvar). Returns (loss, logs)."""
    total = None
    logs = {}
    for name in active:
        s = student[name].float()
        mt = tmean[name].detach().float()
        lv = tlogvar[name].detach().float().clamp(_LOGVAR_MIN, _LOGVAR_MAX)
        prec = torch.exp(-lv)                                    # (B,n_fg,dim)
        per = (prec * (s - mt) ** 2).mean()
        total = per if total is None else total + per
        logs[f'{name}_gl'] = per.detach()
        logs[f'{name}_std'] = torch.exp(0.5 * lv).mean().detach()
        logs[f'{name}_prec'] = prec.mean().detach()
    n = max(1, len(active))
    return (total / n if total is not None else student[active[0]].new_zeros(())), logs


# harness (_augmented_predict_transunet) builds views [identity, rot90, rot180,
# rot270, hflip, vflip]; align each seg back to the canonical frame to enforce
# augmentation consistency. Only applied when the batch is exactly those 6 views.
def view_consistency(seg_logits):
    if seg_logits.shape[0] != 6:
        return seg_logits.new_zeros(())
    p = torch.softmax(seg_logits, dim=1)                         # (6,C,H,W)
    aligned = torch.stack([
        p[0],
        torch.rot90(p[1], 3, [1, 2]),
        torch.rot90(p[2], 2, [1, 2]),
        torch.rot90(p[3], 1, [1, 2]),
        torch.flip(p[4], [2]),
        torch.flip(p[5], [1]),
    ], dim=0)                                                    # (6,C,H,W) canonical frame
    teacher = aligned.mean(dim=0, keepdim=True).detach()
    return ((aligned - teacher) ** 2).mean()


def anchor_loss(params, src_params):
    total = params[0].new_zeros(())
    for p, s in zip(params, src_params):
        total = total + ((p - s) ** 2).sum()
    return total


def _teacher_std(tlogvar, active):
    stds = [torch.exp(0.5 * tlogvar[n].clamp(_LOGVAR_MIN, _LOGVAR_MAX)).mean() for n in active]
    return float(torch.stack(stds).mean()) if stds else 0.0


class GlobalDescriptorAdapter(nn.Module):
    def __init__(self, model, optimizer, params, active, n_classes,
                 steps=5, episodic=True, mode='full',
                 lambda_ent=1.0, lambda_corr=1.0, lambda_global=1.0,
                 lambda_view=1.0, lambda_anchor=0.0,
                 ent_thresh=0.5, unc_thresh=10.0, min_fg=0.005, log_interval=50):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.params = params
        self.src_params = [p.detach().clone() for p in params]
        self.active = active
        self.n_classes = n_classes
        self.n_fg = max(1, n_classes - 1)
        self.steps = steps
        self.episodic = episodic
        self.mode = mode
        self.update_enabled = mode != 'source_only'
        # mode gates which terms are active
        if mode == 'entropy_only':
            lambda_corr = lambda_global = lambda_view = lambda_anchor = 0.0
        elif mode == 'global_only':
            lambda_ent = lambda_corr = lambda_view = lambda_anchor = 0.0
        self.l_ent, self.l_corr, self.l_g = lambda_ent, lambda_corr, lambda_global
        self.l_v, self.l_a = lambda_view, lambda_anchor
        self.ent_thresh, self.unc_thresh, self.min_fg = ent_thresh, unc_thresh, min_fg
        self.log_interval = log_interval
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)
        self._reset_stats()

    def _reset_stats(self):
        self.stats = {'n': 0, 'skipped': 0, 'updates': 0, 'runtime': 0.0,
                      'sel_ratio': 0.0, 'grad_norm': 0.0, 'mean_std': 0.0,
                      'L_ent': 0.0, 'L_corr': 0.0, 'L_g': 0.0, 'L_view': 0.0, 'L_anchor': 0.0,
                      'pre_fg': 0.0, 'post_fg': 0.0, 'pre_ent': 0.0, 'post_ent': 0.0,
                      'drift': 0.0}

    def reset(self):
        if self.model_state is None:
            raise Exception('cannot reset without saved state')
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)

    @torch.enable_grad()
    def _adapt_step(self, x):
        out = self.model(x, mode='all')
        seg, sdf, desc = out['seg'], out['sdf'], out['descriptors']
        tmean = {k: v['mean'] for k, v in desc.items()}
        tlogvar = {k: v['logvar'] for k, v in desc.items()}

        # reliability / validity (no-update rule)
        prob_fg = torch.softmax(seg, dim=1)[:, 1] if seg.shape[1] == 2 else \
            1 - torch.softmax(seg, dim=1)[:, 0]
        fg = float(prob_fg.mean())
        mean_std = _teacher_std(tlogvar, self.active)
        invalid = (fg < self.min_fg) or (fg > 1 - self.min_fg)
        if 'fg_ratio' in tmean:
            invalid = invalid or (float(tmean['fg_ratio'].mean()) < self.min_fg)
        reliable = not (invalid or (mean_std > self.unc_thresh))
        if not reliable:
            self.optimizer.zero_grad()
            return {'fg': fg, 'mean_std': mean_std}, False

        student = compute_soft_descriptors(seg, self.n_classes, self.active)
        L_g, glogs = global_consistency(student, tmean, tlogvar, self.active)
        L_ent, sel_ratio = selective_entropy(seg, self.ent_thresh)
        L_corr = sdf_seg_corr(seg, sdf)
        L_view = view_consistency(seg)
        L_anchor = anchor_loss(self.params, self.src_params) if self.l_a > 0 else seg.new_zeros(())

        loss = (self.l_ent * L_ent + self.l_corr * L_corr + self.l_g * L_g
                + self.l_v * L_view + self.l_a * L_anchor)

        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = float(torch.sqrt(sum((p.grad.detach() ** 2).sum()
                                         for p in self.params if p.grad is not None) + 1e-12))
        self.optimizer.step()

        logs = {'fg': fg, 'mean_std': mean_std, 'sel_ratio': float(sel_ratio),
                'grad_norm': grad_norm, 'L_ent': float(L_ent.detach()),
                'L_corr': float(L_corr.detach()), 'L_g': float(L_g.detach()),
                'L_view': float(L_view.detach()), 'L_anchor': float(L_anchor.detach())}
        logs.update({k: float(v) for k, v in glogs.items()})
        return logs, True

    @staticmethod
    def _pred_stats(seg):
        prob = torch.softmax(seg, dim=1)
        fg = float(prob[:, 1].mean()) if seg.shape[1] == 2 else float(1 - prob[:, 0].mean())
        ent = float(-(prob * torch.log(prob + 1e-8)).sum(dim=1).mean())
        return fg, ent

    def forward(self, x):
        if self.episodic:
            self.reset()
        t0 = time.time()
        with torch.no_grad():
            pre_seg = self.model(x, mode='seg')
        last, skipped, updates = {}, False, 0
        if self.update_enabled:
            for _ in range(self.steps):
                logs, ok = self._adapt_step(x)
                last = logs
                if not ok:
                    skipped = True
                    break
                updates += 1
        with torch.no_grad():
            post_seg = self.model(x, mode='seg')
        self._accumulate(last, skipped, updates, time.time() - t0, pre_seg, post_seg)
        return post_seg

    def _accumulate(self, logs, skipped, updates, dt, pre_seg, post_seg):
        s = self.stats
        s['n'] += 1
        s['runtime'] += dt
        s['updates'] += updates
        if skipped:
            s['skipped'] += 1
        pre_fg, pre_ent = self._pred_stats(pre_seg)
        post_fg, post_ent = self._pred_stats(post_seg)
        s['pre_fg'] += pre_fg; s['post_fg'] += post_fg
        s['pre_ent'] += pre_ent; s['post_ent'] += post_ent
        for k in ('sel_ratio', 'grad_norm', 'mean_std', 'L_ent', 'L_corr', 'L_g', 'L_view', 'L_anchor'):
            s[k] += float(logs.get(k, 0.0))
        s['drift'] += float(torch.sqrt(sum(((p - q) ** 2).sum()
                             for p, q in zip(self.params, self.src_params)) + 1e-12))
        if self.log_interval and s['n'] % self.log_interval == 0:
            import logging
            logging.info('[gda] {} samples | mode {} | skipped {} | sel {:.3f} | gradN {:.4f} | '
                         'stdT {:.3f} | Lg {:.4f} Lent {:.4f} Lcorr {:.4f} Lview {:.4f} | '
                         'fg {:.3f}->{:.3f} ent {:.3f}->{:.3f}'.format(
                             s['n'], self.mode, s['skipped'], s['sel_ratio'] / s['n'],
                             s['grad_norm'] / max(1, s['n'] - s['skipped']),
                             s['mean_std'] / s['n'], s['L_g'] / s['n'], s['L_ent'] / s['n'],
                             s['L_corr'] / s['n'], s['L_view'] / s['n'],
                             s['pre_fg'] / s['n'], s['post_fg'] / s['n'],
                             s['pre_ent'] / s['n'], s['post_ent'] / s['n']))

    def log_summary(self, logger):
        s = self.stats
        n = max(1, s['n'])
        upd = max(1, s['n'] - s['skipped'])
        logger.info('=== global_descriptor_adaptor summary ({} mode) ==='.format(self.mode))
        logger.info('forward-calls: {} | skipped(no-update): {} | mean updates/call: {:.2f} | '
                    'mean runtime/call: {:.3f}s'.format(s['n'], s['skipped'], s['updates'] / n, s['runtime'] / n))
        logger.info('mean selected-pixel ratio: {:.4f} | mean grad-norm: {:.5f} | mean param drift(||θ-θsrc||): {:.5f}'.format(
            s['sel_ratio'] / n, s['grad_norm'] / upd, s['drift'] / n))
        logger.info('mean teacher descriptor std (uncertainty): {:.4f}'.format(s['mean_std'] / n))
        logger.info('mean losses -> L_global {:.4f} | L_entropy {:.4f} | L_corr {:.4f} | L_view {:.4f} | L_anchor {:.4f}'.format(
            s['L_g'] / n, s['L_ent'] / n, s['L_corr'] / n, s['L_view'] / n, s['L_anchor'] / n))
        logger.info('pre/post foreground-frac: {:.4f} -> {:.4f} | pre/post mean-entropy: {:.4f} -> {:.4f}'.format(
            s['pre_fg'] / n, s['post_fg'] / n, s['pre_ent'] / n, s['post_ent'] / n))


def setup_tta(model, active=None, n_classes=2, lr=1e-4, steps=5, episodic=True, mode='full',
              trainable_affine_layers=None, lambda_ent=1.0, lambda_corr=1.0, lambda_global=1.0,
              lambda_view=1.0, lambda_anchor=0.0, ent_thresh=0.5, unc_thresh=10.0,
              min_fg=0.005, log_interval=50):
    active = resolve_active(active)
    norm_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_types)
    # freeze the global-descriptor heads (teacher) explicitly, incl. its LayerNorm trunk
    if hasattr(model, 'gdm'):
        for p in model.gdm.parameters():
            p.requires_grad_(False)
    params, names = collect_norm_params_excl(model, norm_types, exclude='gdm')
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    return GlobalDescriptorAdapter(
        model, optimizer, params, active, n_classes, steps=steps, episodic=episodic, mode=mode,
        lambda_ent=lambda_ent, lambda_corr=lambda_corr, lambda_global=lambda_global,
        lambda_view=lambda_view, lambda_anchor=lambda_anchor,
        ent_thresh=ent_thresh, unc_thresh=unc_thresh, min_fg=min_fg, log_interval=log_interval)
