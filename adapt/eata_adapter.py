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
            raise ValueError(
                f"Unsupported affine layer '{item}'. "
                "Use one of: bn, ln, gn."
            )
        layer_cls = alias_to_type[key]
        if layer_cls not in resolved:
            resolved.append(layer_cls)
    if not resolved:
        raise ValueError("trainable_affine_layers resolved to empty set.")
    return tuple(resolved)


class EATAAdapter(nn.Module):
    """
    EATA-style test-time adaptation for GS-TransUNet.

    The sample selection follows EATA:
    1. Reliability filtering by classification entropy.
    2. Redundancy filtering by cosine distance to the moving-average prediction.

    The optimized losses follow adapt/adapter.py:
    1. mask entropy
    2. classification entropy
    3. attention entropy
    4. attention-mask correlation
    5. dual-task consistency
    """

    def __init__(self, model, optimizer, fishers=None, fisher_alpha=2000.0,
                 steps=1, episodic=False, e_margin=0.5, d_margin=0.05,
                 lambda_cls=1.0, lambda_mask=1.0, lambda_att=1.0,
                 lambda_corr=1.0, lambda_dual=1.0):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0, "EATA requires >= 1 step(s) to forward and update"
        self.episodic = episodic

        self.e_margin = e_margin
        self.d_margin = d_margin
        self.current_model_probs = None
        self.num_samples_update_1 = 0
        self.num_samples_update_2 = 0

        self.fishers = fishers
        self.fisher_alpha = fisher_alpha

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
            outputs, num_counts_2, num_counts_1, updated_probs = forward_and_adapt_eata(
                x=x,
                model=self.model,
                optimizer=self.optimizer,
                fishers=self.fishers,
                e_margin=self.e_margin,
                current_model_probs=self.current_model_probs,
                fisher_alpha=self.fisher_alpha,
                d_margin=self.d_margin,
                lambda_cls=self.lambda_cls,
                lambda_mask=self.lambda_mask,
                lambda_att=self.lambda_att,
                lambda_corr=self.lambda_corr,
                lambda_dual=self.lambda_dual,
            )
            self.num_samples_update_2 += num_counts_2
            self.num_samples_update_1 += num_counts_1
            self.current_model_probs = updated_probs

        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
        self.current_model_probs = None
        self.num_samples_update_1 = 0
        self.num_samples_update_2 = 0

    def reset_steps(self, new_steps):
        self.steps = new_steps


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def _split_segmentation_branches(preds):
    if preds.shape[1] == 4:
        return [preds[:, 0:2, ...], preds[:, 2:4, ...]]
    return [preds]


def _split_dt_branches(dt_preds):
    if dt_preds is not None and dt_preds.dim() == 4 and dt_preds.shape[1] == 2:
        return [dt_preds[:, 0:1, ...], dt_preds[:, 1:2, ...]]
    return [dt_preds]


def mask_entropy_loss(preds, e_margin):
    branch_entropys = []
    for branch_logits in _split_segmentation_branches(preds):
        preds_softmax = torch.softmax(branch_logits, dim=1)
        pixel_entropy = -(preds_softmax * torch.log(preds_softmax + 1e-8)).sum(dim=1)
        branch_entropys.append(pixel_entropy.flatten(1).mean(1))
    entropys = sum(branch_entropys) / len(branch_entropys)
    return eata_weighted_entropy_loss(entropys, e_margin)


def eata_weighted_entropy_loss(entropys, e_margin): #Reliable sample criteration
    reliable_mask = entropys < e_margin
    reliable_entropys = entropys[reliable_mask]
    if reliable_entropys.numel() == 0:
        return entropys.sum() * 0.0
    coeff = 1 / torch.exp(reliable_entropys.detach() - e_margin)
    return reliable_entropys.mul(coeff).mean(0)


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


def _eata_selected_ids(cls_logits, e_margin, current_model_probs, d_margin):
    entropys = softmax_entropy(cls_logits)
    reliable_ids = torch.where(entropys < e_margin)[0]
    if reliable_ids.numel() == 0:
        return reliable_ids, 0, 0, update_model_probs(current_model_probs, cls_logits.new_empty((0, cls_logits.shape[1])))

    reliable_probs = cls_logits[reliable_ids].softmax(1)
    num_counts_1 = reliable_ids.numel()

    if current_model_probs is not None:
        cosine_similarities = F.cosine_similarity(current_model_probs.unsqueeze(0), reliable_probs, dim=1)
        non_redundant = torch.where(torch.abs(cosine_similarities) < d_margin)[0]
        selected_ids = reliable_ids[non_redundant]
        selected_probs = reliable_probs[non_redundant]
    else:
        selected_ids = reliable_ids
        selected_probs = reliable_probs

    updated_probs = update_model_probs(current_model_probs, selected_probs)
    return selected_ids, selected_ids.numel(), num_counts_1, updated_probs


@torch.enable_grad()
def forward_and_adapt_eata(x, model, optimizer, fishers, e_margin, current_model_probs,
                           fisher_alpha=2000.0, d_margin=0.05,
                           lambda_cls=1.0, lambda_mask=1.0, lambda_att=1.0,
                           lambda_corr=1.0, lambda_dual=1.0):
    """Forward and adapt on selected reliable/non-redundant samples."""
    outputs = model(x)
    preds, dt_preds, cls_logits, att_maps, ds_mask_logits = outputs

    selected_ids, num_counts_2, num_counts_1, updated_probs = _eata_selected_ids(
        cls_logits, e_margin, current_model_probs, d_margin)

    if selected_ids.numel() == 0:
        optimizer.zero_grad()
        return outputs, num_counts_2, num_counts_1, updated_probs

    preds_sel = preds[selected_ids]
    dt_preds_sel = dt_preds[selected_ids] if dt_preds is not None else None
    cls_logits_sel = cls_logits[selected_ids]
    att_maps_sel = [att[selected_ids] for att in att_maps]

    # 1. Baseline/Tent-style mask entropy with EATA reliability reweighting.
    loss_mask_entropy = mask_entropy_loss(preds_sel, e_margin)

    # 2. Baseline/Tent-style class entropy with EATA reliability reweighting.
    loss_cls_entropy = eata_weighted_entropy_loss(softmax_entropy(cls_logits_sel), e_margin)

    # 3. Proposal: attention entropy.
    loss_att_entropy = attention_entropy_loss(att_maps)

    # 4. Proposal: attention-mask correlation.
    loss_correlation = correlation_loss(preds, att_maps)

    # 5. Proposal: dual-task consistency.
    loss_dual = dual_consistency_loss(preds_sel, dt_preds_sel)

    loss = (lambda_mask * loss_mask_entropy) + \
           (lambda_cls * loss_cls_entropy) + \
           (lambda_att * loss_att_entropy) + \
           (lambda_corr * loss_correlation) + \
           (lambda_dual * loss_dual)

    if fishers is not None:
        ewc_loss = 0
        for name, param in model.named_parameters():
            if name in fishers:
                ewc_loss += fisher_alpha * (fishers[name][0] * (param - fishers[name][1]) ** 2).sum()
        loss = loss + ewc_loss

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    return outputs, num_counts_2, num_counts_1, updated_probs


def update_model_probs(current_model_probs, new_probs):
    if current_model_probs is None:
        if new_probs.size(0) == 0:
            return None
        with torch.no_grad():
            return new_probs.mean(0)

    if new_probs.size(0) == 0:
        with torch.no_grad():
            return current_model_probs

    with torch.no_grad():
        return 0.9 * current_model_probs + 0.1 * new_probs.mean(0)


def collect_params(model, norm_layer_types=(nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
    """Collect affine scale/shift params from selected normalization layers."""
    params = []
    names = []
    for nm, m in model.named_modules():
        if isinstance(m, norm_layer_types):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names


def compute_fishers(model, fisher_loader, max_batches=None):
    """
    Compute EATA Fisher items from a source/fisher loader.

    This follows Benchmark-TTA:
    - use model predictions as pseudo-labels;
    - backprop classification CE;
    - approximate Fisher by averaged squared gradients;
    - save both Fisher and the original parameter value.
    """
    if fisher_loader is None:
        return None

    train_loss_fn = nn.CrossEntropyLoss().cuda()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    ewc_optimizer = torch.optim.SGD(trainable_params, lr=0.001)
    fishers = {}
    num_iters = 0

    model.train()
    for iter_, batch in enumerate(fisher_loader, start=1):
        if max_batches is not None and iter_ > max_batches:
            break

        images = batch[0] if isinstance(batch, (list, tuple)) else batch
        images = images.float().cuda(non_blocking=True)
        outputs = model(images)
        cls_logits = outputs[2] if isinstance(outputs, (list, tuple)) else outputs
        targets = cls_logits.detach().argmax(1)
        loss = train_loss_fn(cls_logits, targets)
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            fisher = param.grad.detach().clone() ** 2
            if name in fishers:
                fisher = fisher + fishers[name][0]
            fishers[name] = [fisher, param.detach().clone()]

        ewc_optimizer.zero_grad()
        num_iters += 1

    if num_iters == 0:
        del ewc_optimizer
        return None

    for name in fishers:
        fishers[name][0] = fishers[name][0] / num_iters

    del ewc_optimizer
    return fishers


def copy_model_and_optimizer(model, optimizer):
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    # Use inference_mode because test_tta may monkey-patch torch.no_grad.
    with torch.inference_mode():
        model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model, norm_layer_types=(nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, norm_layer_types):
            m.requires_grad_(True)
            if isinstance(m, nn.BatchNorm2d):
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
    return model


def check_model(model):
    is_training = model.training
    assert is_training, "EATA needs train mode: call model.train()"
    param_grads = [p.requires_grad for p in model.parameters()]
    has_any_params = any(param_grads)
    has_all_params = all(param_grads)
    assert has_any_params, "EATA needs params to update: check which require grad"
    assert not has_all_params, "EATA should not update all params: check which require grad"
    has_norm = any([isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)) for m in model.modules()])
    assert has_norm, "EATA needs normalization layers for its optimization"


def setup_eata_tta(model, lr=0.001, steps=1, episodic=False,
                   lambda_cls=1.0, lambda_mask=1.0, lambda_att=1.0,
                   lambda_corr=1.0, lambda_dual=1.0,
                   e_margin=0.5, d_margin=0.05,
                   fishers=None, fisher_alpha=2000.0,
                   fisher_loader=None, fisher_max_batches=None,
                   trainable_affine_layers=None):
    norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types)
    params, param_names = collect_params(model, norm_layer_types=norm_layer_types)

    if fishers is None and fisher_loader is not None:
        fishers = compute_fishers(model, fisher_loader, max_batches=fisher_max_batches)

    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    tta_model = EATAAdapter(
        model=model,
        optimizer=optimizer,
        fishers=fishers,
        fisher_alpha=fisher_alpha,
        steps=steps,
        episodic=episodic,
        e_margin=e_margin,
        d_margin=d_margin,
        lambda_cls=lambda_cls,
        lambda_mask=lambda_mask,
        lambda_att=lambda_att,
        lambda_corr=lambda_corr,
        lambda_dual=lambda_dual,
    )
    return tta_model


setup_tta = setup_eata_tta
