import os
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_affine_layer_types(trainable_affine_layers=None):
    alias_to_type = {
        "bn": nn.BatchNorm2d,
        "ln": nn.LayerNorm,
        "gn": nn.GroupNorm,
    }
    if trainable_affine_layers is None:
        return (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)

    resolved = []
    for item in trainable_affine_layers:
        key = str(item).strip().lower()
        if key not in alias_to_type:
            raise ValueError(f"Unsupported affine layer '{item}'. Use one of: bn, ln, gn.")
        layer_cls = alias_to_type[key]
        if layer_cls not in resolved:
            resolved.append(layer_cls)
    if not resolved:
        raise ValueError("trainable_affine_layers resolved to empty set.")
    return tuple(resolved)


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
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]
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

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


class SARAdapter(nn.Module):
    """
    SAR-style test-time adaptation for GS-TransUNet.

    Loss 1 and 2 use SAR reliable entropy minimization + SAM update:
    1. mask entropy
    2. classification entropy

    Loss 3, 4, 5 keep the proposal losses from adapt/adapter.py:
    3. attention entropy
    4. attention-mask correlation
    5. dual-task consistency
    """

    def __init__(self, model, optimizer, steps=1, episodic=False,
                 e_margin=0.5,
                 lambda_cls=1.0, lambda_mask=1.0, lambda_att=1.0,
                 lambda_corr=1.0, lambda_dual=1.0):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic

        self.margin_e0 = e_margin
        self.ema = None

        self.lambda_cls = lambda_cls
        self.lambda_mask = lambda_mask
        self.lambda_att = lambda_att
        self.lambda_corr = lambda_corr
        self.lambda_dual = lambda_dual

        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()

        for _ in range(self.steps):
            outputs, ema = forward_and_adapt_sar(
                x=x,
                model=self.model,
                optimizer=self.optimizer,
                margin=self.margin_e0,
                ema=self.ema,
                lambda_cls=self.lambda_cls,
                lambda_mask=self.lambda_mask,
                lambda_att=self.lambda_att,
                lambda_corr=self.lambda_corr,
                lambda_dual=self.lambda_dual,
            )
            self.ema = ema

        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
        self.ema = None

    def reset_steps(self, new_steps):
        self.steps = new_steps


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def update_ema(ema, new_data):
    if ema is None:
        return new_data
    with torch.no_grad():
        return 0.9 * ema + 0.1 * new_data


def _split_segmentation_branches(preds):
    if preds.shape[1] == 4:
        return [preds[:, 0:2, ...], preds[:, 2:4, ...]]
    return [preds]


def _split_dt_branches(dt_preds):
    if dt_preds is not None and dt_preds.dim() == 4 and dt_preds.shape[1] == 2:
        return [dt_preds[:, 0:1, ...], dt_preds[:, 1:2, ...]]
    return [dt_preds]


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


def sar_entropy_losses(preds, cls_logits, margin):
    loss_mask_entropy = reliable_entropy_mean(mask_entropy_per_sample(preds), margin)
    loss_cls_entropy = reliable_entropy_mean(softmax_entropy(cls_logits), margin)
    return loss_mask_entropy, loss_cls_entropy


def add_weighted_loss(loss_terms, fallback_tensor):
    active_losses = []
    for loss_value, loss_weight in loss_terms:
        if loss_weight == 0 or loss_value is None:
            continue
        active_losses.append(loss_weight * loss_value)
    if not active_losses:
        return None
    return sum(active_losses)


def attention_entropy_loss(att_maps):
    last_att_maps = att_maps[-1]
    last_att_maps_cls = torch.mean(last_att_maps, 1)[:, 0, 1:]
    att_probs = last_att_maps_cls / (last_att_maps_cls.sum(dim=1, keepdim=True) + 1e-8)
    return -(att_probs * torch.log(att_probs + 1e-8)).sum(dim=1).mean(0)


def correlation_loss(preds, att_maps):
    last_att_maps = att_maps[-1]
    last_att_maps_cls = torch.mean(last_att_maps, 1)[:, 0, 1:]
    att_probs = last_att_maps_cls / (last_att_maps_cls.sum(dim=1, keepdim=True) + 1e-8)

    losses = []
    for branch_logits in _split_segmentation_branches(preds):
        branch_softmax = torch.softmax(branch_logits, dim=1)
        preds_fg = branch_softmax[:, 1, ...].unsqueeze(1)
        preds_resize = F.interpolate(preds_fg, size=(14, 14), mode='bilinear', align_corners=False)
        preds_resize = preds_resize.squeeze(1).view(branch_logits.shape[0], -1)
        fg = (att_probs*preds_resize).sum(dim=1)
        bg = (att_probs*(1-preds_resize)).sum(dim=1)
        lambda_weight = float(os.environ.get("CORR_FG_WEIGHT", "0.5"))
        losses.append(- (lambda_weight * fg.mean(0) + (1 - lambda_weight) * bg.mean(0)))
    return sum(losses) / len(losses)


def dual_consistency_loss(preds, dt_preds):
    pred_branches = _split_segmentation_branches(preds)
    dt_branches = _split_dt_branches(dt_preds)
    if len(pred_branches) != len(dt_branches):
        return preds.new_tensor(0.0)

    losses = []
    for branch_logits, branch_dt in zip(pred_branches, dt_branches):
        if branch_dt is None:
            continue
        dis_to_mask = torch.sigmoid(-1500 * branch_dt)
        losses.append(torch.mean((torch.cat((1 - dis_to_mask, dis_to_mask), 1) - branch_logits) ** 2))
    if not losses:
        return preds.new_tensor(0.0)
    return sum(losses) / len(losses)


@torch.enable_grad()
def forward_and_adapt_sar(x, model, optimizer, margin, ema,
                          lambda_cls=1.0, lambda_mask=1.0,
                          lambda_att=1.0, lambda_corr=1.0, lambda_dual=1.0):
    optimizer.zero_grad()

    # First forward at current weights.
    outputs = model(x)
    preds, dt_preds, cls_logits, att_maps, ds_mask_logits = outputs

    # 1. SAR mask entropy: reliable entropy minimization for segmentation masks.
    # Pixels are averaged into per-sample entropy; samples with entropy >= margin are ignored.
    # For 2-head REFUGE models, cup and disk entropies are averaged.
    loss_mask_entropy, loss_cls_entropy = sar_entropy_losses(preds, cls_logits, margin)

    # 3. Proposal: attention entropy minimization.
    # Encourage CLS-to-patch attention to become concentrated.
    loss_att_entropy = attention_entropy_loss(att_maps)

    # 4. Proposal: attention-mask correlation.
    # Encourage foreground mask probability to overlap with CLS attention.
    loss_correlation = correlation_loss(preds, att_maps)

    # 5. Proposal: dual-task consistency.
    # Enforce consistency between distance-transform output and segmentation logits.
    loss_dual = dual_consistency_loss(preds, dt_preds)

    # 2. SAR classification entropy is included in sar_entropy_losses above.
    loss = add_weighted_loss([
        (loss_mask_entropy, lambda_mask),
        (loss_cls_entropy, lambda_cls),
        (loss_att_entropy, lambda_att),
        (loss_correlation, lambda_corr),
        (loss_dual, lambda_dual),
    ], preds)
    if loss is None:
        return outputs, ema
    loss.backward()

    # First SAM step: move weights to the local sharpness direction.
    optimizer.first_step(zero_grad=True)

    # Second forward at perturbed weights. SAR computes the final gradient here.
    outputs_second = model(x)
    preds, dt_preds, cls_logits, att_maps, ds_mask_logits = outputs_second

    # 1. SAR mask entropy at perturbed weights.
    loss_mask_entropy, loss_cls_entropy = sar_entropy_losses(preds, cls_logits, margin)

    # 3. Proposal: attention entropy at perturbed weights.
    loss_att_entropy = attention_entropy_loss(att_maps)

    # 4. Proposal: attention-mask correlation at perturbed weights.
    loss_correlation = correlation_loss(preds, att_maps)

    # 5. Proposal: dual-task consistency at perturbed weights.
    loss_dual = dual_consistency_loss(preds, dt_preds)

    # 2. SAR classification entropy is included in sar_entropy_losses above.
    loss_second = add_weighted_loss([
        (loss_mask_entropy, lambda_mask),
        (loss_cls_entropy, lambda_cls),
        (loss_att_entropy, lambda_att),
        (loss_correlation, lambda_corr),
        (loss_dual, lambda_dual),
    ], preds)
    if loss_second is None:
        optimizer.second_step(zero_grad=True)
        return outputs, ema

    if not torch.isnan(loss_second.detach()):
        ema = update_ema(ema, loss_second.detach().item())

    # Second SAM step: restore original weights, then apply update using perturbed gradients.
    loss_second.backward()
    optimizer.second_step(zero_grad=True)

    return outputs, ema


def collect_params(model, norm_layer_types=(nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
    params = []
    names = []
    for nm, m in model.named_modules():
        if isinstance(m, norm_layer_types):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names


def copy_model_and_optimizer(model, optimizer):
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    with torch.inference_mode():
        model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model, norm_layer_types=(nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm), keep_bn_stats=False):
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, norm_layer_types):
            m.requires_grad_(True)
            if isinstance(m, nn.BatchNorm2d):
                if keep_bn_stats:
                    m.eval()  # keep source running stats; affine still trainable
                else:
                    m.track_running_stats = False
                    m.running_mean = None
                    m.running_var = None
    return model


def check_model(model):
    is_training = model.training
    assert is_training, "SAR needs train mode: call model.train()"
    param_grads = [p.requires_grad for p in model.parameters()]
    has_any_params = any(param_grads)
    has_all_params = all(param_grads)
    assert has_any_params, "SAR needs params to update: check which require grad"
    assert not has_all_params, "SAR should not update all params: check which require grad"
    has_norm = any([isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)) for m in model.modules()])
    assert has_norm, "SAR needs normalization layers for its optimization"


def setup_sar_tta(model, lr=0.001, steps=1, episodic=False,
                  batch_size=1, reset_constant=0.2, e_margin=0.5,
                  lambda_cls=1.0, lambda_mask=1.0, lambda_att=1.0,
                  lambda_corr=1.0, lambda_dual=1.0,
                  trainable_affine_layers=None):
    norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types)
    params, param_names = collect_params(model, norm_layer_types=norm_layer_types)

    base_optimizer = torch.optim.SGD
    if batch_size == 1:
        lr = 2 * lr
    optimizer = SAM(params, base_optimizer, lr=lr, momentum=0.9)

    tta_model = SARAdapter(
        model=model,
        optimizer=optimizer,
        steps=steps,
        episodic=episodic,
        e_margin=e_margin,
        lambda_cls=lambda_cls,
        lambda_mask=lambda_mask,
        lambda_att=lambda_att,
        lambda_corr=lambda_corr,
        lambda_dual=lambda_dual,
    )
    return tta_model


setup_tta = setup_sar_tta
