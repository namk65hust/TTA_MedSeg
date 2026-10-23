"""PTEA (Zhang et al., ICCV 2025) test-time adapter for the PHASE-1 plain seg model.

Progressive Test-Time Energy Adaptation. A FROZEN source-trained shape-energy model
g_phi scores the seg model's predicted mask patch-wise (sigmoid(g)=P(in-distribution)).
At test time, per image (episodic), update only the seg model's BatchNorm affine
(target-batch stats) for `steps` iterations to push the prediction toward low energy
/ in-distribution: loss = -BCEWithLogits(g_phi(softmax(seg(x))), 0)  (gradient ascent
on the in-dist logit, exactly as run_pttea.py). Repo default: Adam lr 1e-2, 10 iters.
"""
import torch
import torch.nn as nn

from adapt.adapter import (
    resolve_affine_layer_types, collect_params, configure_model,
    copy_model_and_optimizer, load_model_and_optimizer,
)


def _seg(out):
    return out[0] if isinstance(out, (tuple, list)) else out


class PTEAPhase1Adapter(nn.Module):
    def __init__(self, model, energy, optimizer, steps=10, episodic=True):
        super().__init__()
        self.model = model
        self.energy = energy.eval()
        for p in self.energy.parameters():
            p.requires_grad_(False)
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0
        self.episodic = episodic
        self.bce = nn.BCEWithLogitsLoss()
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    @torch.enable_grad()
    def _step(self, x):
        self.optimizer.zero_grad()
        prob = torch.softmax(_seg(self.model(x)), dim=1)   # (B,C,H,W)
        out = self.energy(prob)                            # (B,1,K,K) energy logits
        target = torch.zeros_like(out)
        loss = -self.bce(out, target)                      # maximize in-dist logit (energy down)
        loss.backward()
        self.optimizer.step()

    def forward(self, x):
        if self.episodic:
            self.reset()
        for _ in range(self.steps):
            self._step(x)
        with torch.no_grad():
            return _seg(self.model(x))

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)


def setup_tta(model, energy, lr=1e-2, steps=10, episodic=True, trainable_affine_layers=None,
              keep_bn_stats=False):
    """Set up PTEA: adapt seg-model norm affine (batch-stat) to minimize the frozen
    energy model's energy. Repo defaults lr 1e-2, 10 iters, BN only, episodic."""
    norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types, keep_bn_stats=keep_bn_stats)
    params, _ = collect_params(model, norm_layer_types=norm_layer_types)
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    return PTEAPhase1Adapter(model, energy, optimizer, steps=steps, episodic=episodic)
