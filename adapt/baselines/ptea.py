"""PTEA (Zhang et al., ICCV 2025) test-time adapter for the PHASE-1 plain seg model."""
import torch
import torch.nn as nn

from .common import copy_model_and_optimizer, load_model_and_optimizer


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
