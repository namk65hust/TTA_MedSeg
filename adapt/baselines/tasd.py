"""Shape-Dictionary test-time adapter (Liu et al., AAAI 2023, arXiv 2206.14467)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import copy_model_and_optimizer, load_model_and_optimizer


def _seg(out):
    return out[0] if isinstance(out, (tuple, list)) else out


class ShapeDictPhase1Adapter(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=False, noise_std=0.1,
                 use_dropout=True, lambda_seg=1.0, lambda_coef=1.0):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = max(1, steps)
        self.episodic = episodic
        self.noise_std = noise_std
        self.use_dropout = use_dropout
        self.ls, self.lc = lambda_seg, lambda_coef
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    @torch.enable_grad()
    def _step(self, x):
        self.optimizer.zero_grad()
        seg1, c1 = self.model(x, noise_std=self.noise_std, dropout=self.use_dropout, return_coef=True)
        seg2, c2 = self.model(x, noise_std=self.noise_std, dropout=self.use_dropout, return_coef=True)
        l_seg = ((torch.softmax(seg1, dim=1) - torch.softmax(seg2, dim=1)) ** 2).mean()
        l_coef = (1.0 - F.cosine_similarity(c1, c2, dim=1, eps=1e-8)).mean()
        loss = self.ls * l_seg + self.lc * l_coef
        loss.backward()
        self.optimizer.step()

    def forward(self, x):
        if self.episodic:
            self.reset()
        for _ in range(self.steps):
            self._step(x)
        with torch.no_grad():                                  # clean (unperturbed) prediction
            return _seg(self.model(x, noise_std=0.0, dropout=False))

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
