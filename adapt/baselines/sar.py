"""Original SAR (Niu et al., ICLR 2023) for the PHASE-1 plain segmentation model."""
import torch
import torch.nn as nn

from .common import copy_model_and_optimizer, load_model_and_optimizer


class SAM(torch.optim.Optimizer):
    """Minimal SAM optimizer used by SAR."""

    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                # Restore even when SAR rejects every sample on the second pass.
                old_p = self.state.get(p, {}).pop("old_p", None)
                if old_p is not None:
                    p.copy_(old_p)
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "Sharpness Aware Minimization requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)
        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                for group in self.param_groups for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm

    def state_dict(self):
        state = super().state_dict()
        # SGD momentum lives in the wrapped optimizer, not in SAM's own state.
        state["base_optimizer"] = self.base_optimizer.state_dict()
        return state

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups
        if "base_optimizer" in state_dict:
            self.base_optimizer.load_state_dict(state_dict["base_optimizer"])
            self.param_groups = self.base_optimizer.param_groups
        else:
            # Legacy snapshots did not serialize the base optimizer state.
            self.base_optimizer.state.clear()

def update_ema(ema, new_data):
    if ema is None:
        return new_data
    with torch.no_grad():
        return 0.9 * ema + 0.1 * new_data

def _split_segmentation_branches(preds):
    if preds.shape[1] == 4:
        return [preds[:, 0:2, ...], preds[:, 2:4, ...]]
    return [preds]

def mask_entropy_per_sample(preds):
    branch_entropys = []
    for branch_logits in _split_segmentation_branches(preds):
        preds_softmax = torch.softmax(branch_logits, dim=1)
        pixel_entropy = -(preds_softmax * torch.log(preds_softmax + 1e-8)).sum(dim=1)
        branch_entropys.append(pixel_entropy.flatten(1).mean(1))
    return sum(branch_entropys) / len(branch_entropys)

def reliable_entropy_mean(entropys, margin):
    reliable = entropys[torch.where(entropys < margin)]
    if reliable.numel() == 0:
        return None
    return reliable.mean(0)


def _seg(out):
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.enable_grad()
def forward_and_adapt_sar(x, model, optimizer, margin, ema):
    optimizer.zero_grad()

    # First forward at current weights: reliable entropy over per-sample mask entropy.
    preds = _seg(model(x))
    loss = reliable_entropy_mean(mask_entropy_per_sample(preds), margin)
    if loss is None:                       # no reliable (low-entropy) samples this step
        return preds, ema
    loss.backward()
    optimizer.first_step(zero_grad=True)   # perturb weights to the sharpness direction

    # Second forward at perturbed weights: SAR's final gradient is computed here.
    preds2 = _seg(model(x))
    loss2 = reliable_entropy_mean(mask_entropy_per_sample(preds2), margin)
    if loss2 is None:
        optimizer.second_step(zero_grad=True)
        return preds, ema
    if not torch.isnan(loss2.detach()):
        ema = update_ema(ema, loss2.detach().item())
    loss2.backward()
    optimizer.second_step(zero_grad=True)  # restore weights, apply perturbed-grad update
    return preds, ema


class SARPhase1Adapter(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=True, e_margin=0.5):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0
        self.episodic = episodic
        self.margin_e0 = e_margin
        self.ema = None
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        preds = None
        for _ in range(self.steps):
            preds, self.ema = forward_and_adapt_sar(x, self.model, self.optimizer, self.margin_e0, self.ema)
        return preds

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
        self.ema = None
