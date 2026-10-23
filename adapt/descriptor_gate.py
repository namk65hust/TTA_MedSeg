"""Descriptor-wise reliability gate for gated_global_descriptor_adaptor.

Maps a small set of per-descriptor signals -> a reliability weight w_k in [0,1]
(with hard invalidation -> 0). The gate is NOT trained on target data: a learned
gate is used only if one was saved in the preparation checkpoint (key
'descriptor_gate'); otherwise a fixed, configurable HEURISTIC gate is used.

Signals per descriptor k (all label-free, from the frozen teacher + the student's
initial prediction):
  - uncertainty   : teacher predicted std (aleatoric); high -> less trustworthy
  - instability   : relative std of the teacher mean across appearance-augmented
                    views (aug_std / |mean|); high -> the descriptor is not a stable
                    property of this image under appearance change
  - disagreement  : |teacher_mean - student| / teacher_std  (z-score); extreme ->
                    likely a broken descriptor/segmentation
  - grad_norm     : ||d L_global^k / d theta|| on the student affine params;
                    ~0 -> uninformative direction
  - grad_compat   : cosine( d L_global^k, d L_ref )  (L_ref = selective entropy or
                    view consistency); < 0 -> descriptor pulls against the trusted
                    self-supervised objective
"""
import math

import torch
import torch.nn as nn

SIGNAL_KEYS = ['uncertainty', 'instability', 'disagreement', 'grad_norm', 'grad_compat']


class HeuristicGate:
    """Fixed reliability heuristic. All thresholds are priors (no target tuning)."""

    def __init__(self, u_scale=2.0, i_scale=1.0, compat_min=-0.5,
                 disagree_max=15.0, gn_min=1e-8):
        self.u_scale = u_scale
        self.i_scale = i_scale
        self.compat_min = compat_min
        self.disagree_max = disagree_max
        self.gn_min = gn_min

    def __call__(self, signals):
        """signals: dict descriptor -> dict(SIGNAL_KEYS...). Returns dict descriptor -> w_k."""
        w = {}
        for k, s in signals.items():
            invalid = (
                (s['grad_compat'] < self.compat_min)          # opposes the trusted loss
                or (s['disagreement'] > self.disagree_max)    # student wildly off the teacher
                or (s['grad_norm'] < self.gn_min)             # uninformative direction
                or (not math.isfinite(s['grad_compat']))
            )
            if invalid:
                w[k] = 0.0
                continue
            f_u = math.exp(-s['uncertainty'] / max(self.u_scale, 1e-6))
            f_i = math.exp(-s['instability'] / max(self.i_scale, 1e-6))
            f_c = min(max((s['grad_compat'] + 1.0) / 2.0, 0.0), 1.0)   # cosine [-1,1] -> [0,1]
            w[k] = float(f_u * f_i * f_c)
        return w


class LearnedGate(nn.Module):
    """Tiny MLP over the (normalised) signals -> w_k in (0,1). Used only if loaded
    from a preparation checkpoint; never trained on target data (eval mode)."""

    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(len(SIGNAL_KEYS), hidden), nn.GELU(),
            nn.Linear(hidden, 1), nn.Sigmoid())

    @torch.no_grad()
    def __call__(self, signals):
        self.eval()
        w = {}
        for k, s in signals.items():
            x = torch.tensor([[float(s[key]) for key in SIGNAL_KEYS]], dtype=torch.float32)
            w[k] = float(self.net(x).item())
        return w


def build_gate(prep_ckpt_path=None, heuristic_kwargs=None):
    """Return (gate, source_str). Try to load a learned gate from the prep checkpoint
    (key 'descriptor_gate'); else fall back to the heuristic gate."""
    heuristic_kwargs = heuristic_kwargs or {}
    if prep_ckpt_path:
        try:
            ckpt = torch.load(prep_ckpt_path, map_location='cpu')
            state = ckpt.get('descriptor_gate') if isinstance(ckpt, dict) else None
            if state is not None:
                gate = LearnedGate()
                gate.load_state_dict(state)
                return gate, 'learned(from prep ckpt)'
        except Exception:
            pass
    return HeuristicGate(**heuristic_kwargs), 'heuristic'
