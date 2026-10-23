"""gated_global_descriptor_adaptor — reliability-gated, frozen-teacher upgrade of
global_descriptor_adaptor.

Improvements over global_descriptor_adaptor:
  * A FULLY FROZEN TEACHER (a deep copy of the prepared model — source encoder +
    probabilistic Global Descriptor heads) provides stable, source-consistent
    descriptor guidance (the previous version read the *adapting* encoder).
  * Per target sample the teacher predicts + caches each descriptor's mean and
    uncertainty over the original image AND several appearance-augmented views,
    giving an aug-instability estimate.
  * From the student's INITIAL soft segmentation we compute, per descriptor:
    uncertainty, aug-instability, teacher-student disagreement, gradient norm, and
    gradient compatibility (cosine) with the trusted selective-entropy / view loss.
    A gate (heuristic, or loaded from the prep ckpt; never target-trained) turns
    these into a reliability weight w_k and disables invalid/unreliable descriptors.
  * L_TTA = l_ent*L_ent + l_corr*corr(sdf,seg) + l_g*Σ_k w_k L_global^k
            + l_v*L_view + l_a*L_anchor  (entropy on reliable pixels only; anchor
    keeps the student near the source weights). Adaptation is SKIPPED when the
    aggregated reliability is below a threshold; otherwise 5 (configurable) steps.
  * Only lightweight params (norm affine, GDM excluded) update; episodic or continual.
    Modes: source_only / entropy_only / ungated_global / gated_global / full.
    No target labels are used for adaptation, gating, stopping, or tuning.
"""
import copy
import logging
import time

import torch
import torch.nn as nn

from adapt.adapter import (
    resolve_affine_layer_types, configure_model,
    copy_model_and_optimizer, load_model_and_optimizer,
)
from adapt.global_descriptor_adapter import (
    selective_entropy, sdf_seg_corr, view_consistency, anchor_loss,
    collect_norm_params_excl, _LOGVAR_MIN, _LOGVAR_MAX,
)
from adapt.descriptor_gate import build_gate

try:
    from utils.global_descriptors import compute_soft_descriptors, resolve_active
    from utils.transform_consistency import AppearanceAugmentor
except ImportError:  # pragma: no cover
    import os, sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from utils.global_descriptors import compute_soft_descriptors, resolve_active
    from utils.transform_consistency import AppearanceAugmentor

_MODES = ['source_only', 'entropy_only', 'ungated_global', 'gated_global', 'full']


def _flat_grad(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([g.reshape(-1) if g is not None else p.new_zeros(p.numel())
                      for g, p in zip(grads, params)])


class DescriptorPredictor(nn.Module):
    """BYOL-style asymmetric predictor over the flattened descriptor vector. Residual +
    zero-init last layer => q(x)=x at step 0 (so BYOL-GDA starts identical to plain
    gated-GDA and only departs as it learns). The online branch predicts the (EMA,
    stop-gradient) teacher's descriptor means; this asymmetry is what prevents the
    mean-teacher feedback collapse observed with a naive EMA teacher."""
    def __init__(self, dim, hidden=32):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return x + self.fc2(self.act(self.fc1(x)))


class GatedGlobalDescriptorAdapter(nn.Module):
    def __init__(self, student, teacher, optimizer, params, gate, active, n_classes,
                 steps=5, episodic=True, mode='full', is_rgb=True, num_aug=4,
                 lambda_ent=1.0, lambda_corr=1.0, lambda_global=1.0, lambda_view=1.0, lambda_anchor=0.0,
                 ent_thresh=0.5, min_fg=0.005, gate_skip_thresh=0.1, log_interval=50, teacher_ema=None,
                 no_gate=False, byol=False, byol_hidden=32, teacher_anchor=0.0):
        super().__init__()
        self.student = student
        self.teacher = teacher                      # frozen (teacher_ema=None) OR EMA-of-student (mean teacher)
        self.teacher_ema = teacher_ema              # None -> frozen teacher (current); float momentum -> EMA-updated teacher
        # --- BYOL: asymmetric predictor on the student descriptor branch + leaky teacher->source anchor ---
        self.byol = byol
        self.byol_hidden = byol_hidden
        self.teacher_anchor = teacher_anchor        # >0: after each EMA step, pull teacher back toward the source prior
        self.predictor = None                       # lazily built on first adapt step (needs the flat descriptor dim)
        self.teacher_src = [p.detach().clone() for p in teacher.parameters()] if byol else None
        self.optimizer = optimizer
        self.params = params
        self.src_params = [p.detach().clone() for p in params]
        self.gate = gate
        self.active = active
        self.n_classes = n_classes
        self.n_fg = max(1, n_classes - 1)
        self.steps = steps
        self.episodic = episodic
        self.mode = mode
        self.num_aug = max(1, num_aug)
        self.aug = AppearanceAugmentor(is_rgb=is_rgb)
        self.ent_thresh, self.min_fg, self.gate_skip_thresh = ent_thresh, min_fg, gate_skip_thresh
        self.log_interval = log_interval

        self.update_enabled = mode != 'source_only'
        self.use_global = mode in ('ungated_global', 'gated_global', 'full')
        self.use_gate = mode in ('gated_global', 'full')
        if no_gate:
            self.use_gate = False   # ablation: uniform per-descriptor reliability weight (w_k=1), all loss terms kept
        if mode == 'entropy_only':
            lambda_corr = lambda_global = lambda_view = lambda_anchor = 0.0
        elif mode in ('ungated_global', 'gated_global'):
            lambda_ent = lambda_corr = lambda_view = lambda_anchor = 0.0
        self.l_ent, self.l_corr, self.l_g = lambda_ent, lambda_corr, lambda_global
        self.l_v, self.l_a = lambda_view, lambda_anchor

        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.student, self.optimizer)
        self._reset_stats()

    # ---- episodic reset (student only; teacher persists — frozen or EMA-accumulated) ----
    def reset(self):
        load_model_and_optimizer(self.student, self.optimizer, self.model_state, self.optimizer_state)

    # ---- mean-teacher: EMA-update teacher params toward the (adapting) student ----
    @torch.no_grad()
    def _ema_update_teacher(self):
        m = self.teacher_ema
        for tp, sp in zip(self.teacher.parameters(), self.student.parameters()):
            tp.mul_(m).add_(sp.detach(), alpha=1.0 - m)
        # BYOL-GDA stabilizer: leaky re-anchor to the source prior so the EMA teacher
        # stays a *valid anatomical* shape prior (BYOL avoids representational collapse;
        # this avoids semantic drift of the target under domain shift).
        if self.byol and self.teacher_anchor > 0 and self.teacher_src is not None:
            a = self.teacher_anchor
            for tp, tsp in zip(self.teacher.parameters(), self.teacher_src):
                tp.mul_(1.0 - a).add_(tsp, alpha=a)

    # ---- BYOL predictor: lazily build (once the flat descriptor dim is known) + predict ----
    def _ensure_predictor(self, sdesc):
        if self.predictor is not None:
            return
        dim = int(sum(sdesc[k].numel() for k in self.active))
        dev = next(self.student.parameters()).device
        self.predictor = DescriptorPredictor(dim, self.byol_hidden).to(dev)
        self.optimizer.add_param_group({'params': list(self.predictor.parameters())})
        logging.info('[BYOL-GDA] built descriptor predictor (dim={}, hidden={}); added to optimizer'.format(
            dim, self.byol_hidden))

    def _predict(self, sdesc):
        """Apply the predictor to the flattened student descriptors, reshape back per key."""
        flat = torch.cat([sdesc[k].reshape(-1) for k in self.active])
        q = self.predictor(flat)
        out, i = {}, 0
        for k in self.active:
            n = sdesc[k].numel()
            out[k] = q[i:i + n].reshape(sdesc[k].shape)
            i += n
        return out

    # ---- teacher: cache mean/uncertainty/instability over original + appearance views ----
    @torch.no_grad()
    def _teacher_cache(self, x0):
        views = [x0] + [self.aug(x0) for _ in range(self.num_aug)]
        means = {k: [] for k in self.active}
        logvars = {k: [] for k in self.active}
        for v in views:
            d = self.teacher(v, mode='descriptors')
            for k in self.active:
                means[k].append(d[k]['mean'])
                logvars[k].append(d[k]['logvar'])
        cache = {}
        for k in self.active:
            M = torch.stack(means[k], 0)                              # (V+1,1,n_fg,dim)
            L = torch.stack(logvars[k], 0).clamp(_LOGVAR_MIN, _LOGVAR_MAX)
            cache[k] = {'mean': M.mean(0), 'logvar': L.mean(0),
                        'std': torch.exp(0.5 * L).mean(0),
                        'instability': M.std(0)}
        return cache

    # ---- per-descriptor signals from the student's INITIAL prediction + gate ----
    @torch.enable_grad()
    def _compute_gate(self, x, cache):
        out = self.student(x, mode='all')
        seg = out['seg']
        sdesc = compute_soft_descriptors(seg[0:1], self.n_classes, self.active)
        # trusted reference gradient (selective entropy; fall back to view consistency)
        L_ref = selective_entropy(seg, self.ent_thresh)[0]
        g_ref = _flat_grad(L_ref, self.params)
        if float(g_ref.norm()) < 1e-8:
            g_ref = _flat_grad(view_consistency(seg), self.params)
        gref_n = g_ref.norm() + 1e-12
        signals = {}
        for k in self.active:
            mt = cache[k]['mean']
            prec = torch.exp(-cache[k]['logvar'])
            L_k = (prec * (sdesc[k] - mt) ** 2).mean()
            g_k = _flat_grad(L_k, self.params)
            gc = float((g_k @ g_ref) / (g_k.norm() * gref_n + 1e-12))
            unc = float(cache[k]['std'].mean())
            inst = float((cache[k]['instability'] / (cache[k]['mean'].abs() + 1e-6)).mean())
            dis = float(((sdesc[k].detach() - mt).abs() / (cache[k]['std'] + 1e-6)).mean())
            signals[k] = {'uncertainty': unc, 'instability': inst, 'disagreement': dis,
                          'grad_norm': float(g_k.norm()), 'grad_compat': gc}
        self.optimizer.zero_grad(set_to_none=True)
        w = self.gate(signals) if self.use_gate else {k: 1.0 for k in self.active}
        return signals, w

    # ---- one gated adaptation step ----
    @torch.enable_grad()
    def _adapt_step(self, x, cache, w):
        out = self.student(x, mode='all')
        seg, sdf = out['seg'], out['sdf']
        L_ent, sel = selective_entropy(seg, self.ent_thresh)
        L_corr = sdf_seg_corr(seg, sdf)
        L_view = view_consistency(seg)
        L_anchor = anchor_loss(self.params, self.src_params) if self.l_a > 0 else seg.new_zeros(())
        L_g = seg.new_zeros(())
        if self.use_global and self.l_g > 0:
            sdesc = compute_soft_descriptors(seg[0:1], self.n_classes, self.active)
            if self.byol:
                self._ensure_predictor(sdesc)
                sdesc = self._predict(sdesc)   # BYOL: online predicts the (EMA, stop-grad) teacher means
            for k in self.active:
                if w[k] <= 0:
                    continue
                prec = torch.exp(-cache[k]['logvar']).detach()
                L_g = L_g + w[k] * (prec * (sdesc[k] - cache[k]['mean'].detach()) ** 2).mean()
        loss = (self.l_ent * L_ent + self.l_corr * L_corr + self.l_g * L_g
                + self.l_v * L_view + self.l_a * L_anchor)
        self.optimizer.zero_grad()
        loss.backward()
        gnorm = float(torch.sqrt(sum((p.grad.detach() ** 2).sum()
                                     for p in self.params if p.grad is not None) + 1e-12))
        self.optimizer.step()
        if self.teacher_ema is not None:
            self._ema_update_teacher()
        return {'sel': float(sel), 'gnorm': gnorm, 'L_ent': float(L_ent.detach()),
                'L_corr': float(L_corr.detach()), 'L_g': float(L_g.detach()),
                'L_view': float(L_view.detach())}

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
            pre_seg = self.student(x, mode='seg')
        skipped, updates, signals, w = False, 0, {}, {}
        last = {}
        if self.update_enabled:
            # validity: degenerate student foreground -> skip
            pre_fg, _ = self._pred_stats(pre_seg)
            invalid_geom = (pre_fg < self.min_fg) or (pre_fg > 1 - self.min_fg)
            cache = self._teacher_cache(x[0:1]) if self.use_global else None
            agg_rel = 1.0
            if self.use_global:
                signals, w = self._compute_gate(x, cache)
                agg_rel = sum(w.values()) / max(1, len(w))
            skip_gate = self.use_gate and (agg_rel < self.gate_skip_thresh)
            if invalid_geom or skip_gate:
                skipped = True
            else:
                for _ in range(self.steps):
                    last = self._adapt_step(x, cache, w)
                    updates += 1
        with torch.no_grad():
            post_seg = self.student(x, mode='seg')
        self._accumulate(last, signals, w, skipped, updates, time.time() - t0, pre_seg, post_seg)
        return post_seg

    # ---- logging ----
    def _reset_stats(self):
        self.stats = {'n': 0, 'skipped': 0, 'updates': 0, 'runtime': 0.0, 'sel': 0.0,
                      'gnorm': 0.0, 'drift': 0.0, 'L_ent': 0.0, 'L_corr': 0.0, 'L_g': 0.0,
                      'L_view': 0.0, 'pre_fg': 0.0, 'post_fg': 0.0, 'pre_ent': 0.0, 'post_ent': 0.0}
        self.sig = {k: {s: 0.0 for s in ['uncertainty', 'instability', 'disagreement',
                                         'grad_norm', 'grad_compat', 'w']} for k in self.active}
        self.sig_n = 0

    def _accumulate(self, last, signals, w, skipped, updates, dt, pre_seg, post_seg):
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
        for kk in ('sel', 'gnorm', 'L_ent', 'L_corr', 'L_g', 'L_view'):
            s[kk] += float(last.get(kk, 0.0))
        s['drift'] += float(torch.sqrt(sum(((p - q) ** 2).sum()
                             for p, q in zip(self.params, self.src_params)) + 1e-12))
        if signals:
            self.sig_n += 1
            for k in self.active:
                for sk in ['uncertainty', 'instability', 'disagreement', 'grad_norm', 'grad_compat']:
                    self.sig[k][sk] += signals[k][sk]
                self.sig[k]['w'] += w.get(k, 0.0)
        if self.log_interval and s['n'] % self.log_interval == 0:
            wstr = ' '.join('{}:{:.2f}'.format(k, w.get(k, 0.0)) for k in self.active) if w else '-'
            logging.info('[gated-gda] {} | mode {} | skipped {} | upd {} | gN {:.3f} | '
                         'Lg {:.3f} Lent {:.3f} | fg {:.3f}->{:.3f} | w[{}]'.format(
                             s['n'], self.mode, s['skipped'], updates, float(last.get('gnorm', 0.0)),
                             float(last.get('L_g', 0.0)), float(last.get('L_ent', 0.0)),
                             pre_fg, post_fg, wstr))

    def log_summary(self, logger):
        s = self.stats
        n = max(1, s['n'])
        upd = max(1, s['n'] - s['skipped'])
        logger.info('=== gated_global_descriptor_adaptor summary ({}) ==='.format(self.mode))
        logger.info('forward-calls {} | skipped(no-update) {} | mean updates/call {:.2f} | runtime/call {:.3f}s'.format(
            s['n'], s['skipped'], s['updates'] / n, s['runtime'] / n))
        logger.info('mean sel-pixel {:.4f} | mean grad-norm {:.5f} | mean drift ||θ-θsrc|| {:.5f}'.format(
            s['sel'] / upd, s['gnorm'] / upd, s['drift'] / n))
        logger.info('mean losses -> L_global {:.4f} L_entropy {:.4f} L_corr {:.4f} L_view {:.4f}'.format(
            s['L_g'] / upd, s['L_ent'] / upd, s['L_corr'] / upd, s['L_view'] / upd))
        logger.info('pre/post fg {:.4f}->{:.4f} | pre/post entropy {:.4f}->{:.4f}'.format(
            s['pre_fg'] / n, s['post_fg'] / n, s['pre_ent'] / n, s['post_ent'] / n))
        if self.sig_n:
            sn = self.sig_n
            for k in self.active:
                g = self.sig[k]
                logger.info('  descriptor {:13s} -> w {:.3f} | unc {:.3f} instab {:.3f} disagree {:.2f} '
                            'gradN {:.4f} gradCompat {:+.3f}'.format(
                                k, g['w'] / sn, g['uncertainty'] / sn, g['instability'] / sn,
                                g['disagreement'] / sn, g['grad_norm'] / sn, g['grad_compat'] / sn))


def setup_tta(model, prep_ckpt_path=None, active=None, n_classes=2, lr=1e-4, steps=5,
              episodic=True, mode='full', trainable_affine_layers=None, is_rgb=True, num_aug=4,
              lambda_ent=1.0, lambda_corr=1.0, lambda_global=1.0, lambda_view=1.0, lambda_anchor=0.0,
              ent_thresh=0.5, min_fg=0.005, gate_skip_thresh=0.1, log_interval=50,
              gate_kwargs=None, keep_bn_stats=False, full_params=False, teacher_ema=None, no_gate=False,
              byol=False, byol_hidden=32, teacher_anchor=0.0):
    assert mode in _MODES, f'mode must be one of {_MODES}'
    active = resolve_active(active)
    # frozen teacher = deep copy of the loaded (source) model, BEFORE configuring the student
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    # student: enable norm affine only (default) or ALL params (full_params); keep BN-stat
    # behavior from configure_model; the GDM shape-prior heads stay FROZEN in both cases
    # (they are the reference prior, not adapted).
    norm_types = resolve_affine_layer_types(trainable_affine_layers)
    student = configure_model(model, norm_layer_types=norm_types, keep_bn_stats=keep_bn_stats)
    if full_params:
        student.requires_grad_(True)   # unfreeze conv/decoder/head + norm (BN stat mode preserved)
    if hasattr(student, 'gdm'):
        for p in student.gdm.parameters():
            p.requires_grad_(False)
    if full_params:
        params = [p for p in student.parameters() if p.requires_grad]
    else:
        params, _ = collect_norm_params_excl(student, norm_types, exclude='gdm')
    logging.info('gated-gda trainable params: {} tensors ({} mode)'.format(
        len(params), 'FULL' if full_params else 'norm-affine'))
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    gate, gate_src = build_gate(prep_ckpt_path if mode in ('gated_global', 'full') else None,
                                heuristic_kwargs=gate_kwargs)
    logging.info('gated_global_descriptor_adaptor gate: {}{} | teacher: {}{}'.format(
        gate_src, ' [ABLATION no_gate -> uniform w_k=1]' if no_gate else '',
        'EMA(m={})'.format(teacher_ema) if teacher_ema is not None else 'frozen',
        ' | BYOL predictor (hidden={}, teacher_anchor={})'.format(byol_hidden, teacher_anchor) if byol else ''))
    return GatedGlobalDescriptorAdapter(
        student, teacher, optimizer, params, gate, active, n_classes, steps=steps, episodic=episodic,
        mode=mode, is_rgb=is_rgb, num_aug=num_aug, lambda_ent=lambda_ent, lambda_corr=lambda_corr,
        lambda_global=lambda_global, lambda_view=lambda_view, lambda_anchor=lambda_anchor,
        ent_thresh=ent_thresh, min_fg=min_fg, gate_skip_thresh=gate_skip_thresh, log_interval=log_interval,
        teacher_ema=teacher_ema, no_gate=no_gate, byol=byol, byol_hidden=byol_hidden, teacher_anchor=teacher_anchor)
