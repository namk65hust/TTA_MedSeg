"""Original TENT (Wang et al., ICLR 2021) for the PHASE-1 plain segmentation model."""
import torch
import torch.nn as nn

from .common import copy_model_and_optimizer, load_model_and_optimizer


def softmax_entropy(x):
    """Per-pixel Shannon entropy of the class softmax; x is (B,C,H,W)."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


@torch.enable_grad()
def forward_and_adapt(x, model, optimizer):
    out = model(x)
    preds = out[0] if isinstance(out, (tuple, list)) else out   # phase-1 = single seg tensor
    loss = softmax_entropy(preds).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return preds


class TentPhase1Adapter(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=True):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0
        self.episodic = episodic
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        preds = None
        for _ in range(self.steps):
            preds = forward_and_adapt(x, self.model, self.optimizer)
        return preds

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
