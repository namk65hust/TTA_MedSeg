import os
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torchvision.transforms import ColorJitter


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


class GaussianNoise(nn.Module):
    def __init__(self, mean=0.0, std=0.005):
        super().__init__()
        self.mean = mean
        self.std = std

    def forward(self, img):
        noise = torch.randn_like(img) * self.std + self.mean
        return img + noise


class Clip(nn.Module):
    def __init__(self, min_val=0.0, max_val=1.0):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, img):
        return torch.clip(img, self.min_val, self.max_val)


class ColorJitterPro(ColorJitter):
    def __init__(self, brightness=0, contrast=0, saturation=0, hue=0, gamma=0):
        super().__init__(brightness, contrast, saturation, hue)
        self.gamma = self._check_input(gamma, 'gamma')

    def forward(self, img):
        fn_idx = torch.randperm(5)
        for fn_id in fn_idx:
            if fn_id == 0 and self.brightness is not None:
                factor = torch.tensor(1.0).uniform_(self.brightness[0], self.brightness[1]).item()
                img = TF.adjust_brightness(img, factor)
            if fn_id == 1 and self.contrast is not None:
                factor = torch.tensor(1.0).uniform_(self.contrast[0], self.contrast[1]).item()
                img = TF.adjust_contrast(img, factor)
            if fn_id == 2 and self.saturation is not None:
                factor = torch.tensor(1.0).uniform_(self.saturation[0], self.saturation[1]).item()
                img = TF.adjust_saturation(img, factor)
            if fn_id == 3 and self.hue is not None:
                factor = torch.tensor(1.0).uniform_(self.hue[0], self.hue[1]).item()
                img = TF.adjust_hue(img, factor)
            if fn_id == 4 and self.gamma is not None:
                factor = torch.tensor(1.0).uniform_(self.gamma[0], self.gamma[1]).item()
                img = img.clamp(1e-8, 1.0)
                img = TF.adjust_gamma(img, factor)
        return img


def get_tta_transforms(image_size=224, gaussian_std=0.005, soft=False):
    return transforms.Compose([
        Clip(0.0, 1.0),
        ColorJitterPro(
            brightness=[0.8, 1.2] if soft else [0.6, 1.4],
            contrast=[0.85, 1.15] if soft else [0.7, 1.3],
            saturation=[0.75, 1.25] if soft else [0.5, 1.5],
            hue=[-0.03, 0.03] if soft else [-0.06, 0.06],
            gamma=[0.85, 1.15] if soft else [0.7, 1.3],
        ),
        transforms.Pad(padding=int(image_size / 2), padding_mode='edge'),
        transforms.RandomAffine(
            degrees=[-8, 8] if soft else [-15, 15],
            translate=(1 / 16, 1 / 16),
            scale=(0.95, 1.05) if soft else (0.9, 1.1),
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=0,
        ),
        transforms.GaussianBlur(kernel_size=5, sigma=[0.001, 0.25] if soft else [0.001, 0.5]),
        transforms.CenterCrop(size=image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        GaussianNoise(0, gaussian_std),
        Clip(0.0, 1.0),
    ])


def update_ema_variables(ema_model, model, alpha_teacher):
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data[:] = alpha_teacher * ema_param.data[:] + (1 - alpha_teacher) * param.data[:]
    return ema_model


class CoTTAAdapter(nn.Module):
    """CoTTA-style test-time adaptation for GS-TransUNet."""

    def __init__(self, model, optimizer, steps=1, episodic=False,
                 mt_alpha=0.999, rst_m=0.01, ap=0.92, num_aug=32,
                 image_size=224, lambda_cls=1.0, lambda_mask=1.0,
                 lambda_att=1.0, lambda_corr=1.0, lambda_dual=1.0):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0, "CoTTA requires >= 1 step(s) to forward and update"
        self.episodic = episodic
        self.mt = mt_alpha
        self.rst = rst_m
        self.ap = ap
        self.num_aug = num_aug
        self.lambda_cls = lambda_cls
        self.lambda_mask = lambda_mask
        self.lambda_att = lambda_att
        self.lambda_corr = lambda_corr
        self.lambda_dual = lambda_dual
        self.transform = get_tta_transforms(image_size=image_size)

        self.model_state, self.optimizer_state, self.model_ema, self.model_anchor = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()

        for _ in range(self.steps):
            outputs = forward_and_adapt_cotta(
                x=x,
                model=self.model,
                optimizer=self.optimizer,
                model_ema=self.model_ema,
                model_anchor=self.model_anchor,
                model_state=self.model_state,
                transform=self.transform,
                mt_alpha=self.mt,
                rst_m=self.rst,
                ap=self.ap,
                num_aug=self.num_aug,
                lambda_cls=self.lambda_cls,
                lambda_mask=self.lambda_mask,
                lambda_att=self.lambda_att,
                lambda_corr=self.lambda_corr,
                lambda_dual=self.lambda_dual,
            )
            self.model_ema = update_ema_variables(self.model_ema, self.model, self.mt)

        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
        self.model_state, self.optimizer_state, self.model_ema, self.model_anchor = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def reset_steps(self, new_steps):
        self.steps = new_steps


def _split_segmentation_branches(preds):
    if preds.shape[1] == 4:
        return [preds[:, 0:2, ...], preds[:, 2:4, ...]]
    return [preds]


def _unpack_outputs(outputs):
    return outputs


def _pack_outputs(preds, dt_preds, cls_logits, att_maps, ds_mask_logits):
    return preds, dt_preds, cls_logits, att_maps, ds_mask_logits


def _average_outputs(outputs_list):
    preds = torch.stack([o[0] for o in outputs_list]).mean(0)
    dt_preds = torch.stack([o[1] for o in outputs_list]).mean(0)
    cls_logits = torch.stack([o[2] for o in outputs_list]).mean(0)
    att_maps = outputs_list[0][3]
    ds_mask_logits = torch.stack([o[4] for o in outputs_list]).mean(0)
    return _pack_outputs(preds, dt_preds, cls_logits, att_maps, ds_mask_logits)


def symmetric_softmax_entropy(student_logits, teacher_logits):
    """Symmetric soft cross-entropy used by CoTTA student-teacher distillation."""
    return -0.5 * (teacher_logits.softmax(1) * student_logits.log_softmax(1)).sum(1) - \
           0.5 * (student_logits.softmax(1) * teacher_logits.log_softmax(1)).sum(1)


def mask_confidence_per_sample(preds):
    branch_confidences = []
    for branch_logits in _split_segmentation_branches(preds):
        branch_prob = torch.softmax(branch_logits, dim=1)
        pixel_confidence = branch_prob.max(dim=1)[0]
        branch_confidences.append(pixel_confidence.flatten(1).mean(1))
    return sum(branch_confidences) / len(branch_confidences)


def prediction_confidence_per_sample(outputs):
    preds, _, cls_logits, _, _ = _unpack_outputs(outputs)
    cls_confidence = torch.softmax(cls_logits, dim=1).max(1)[0]
    mask_confidence = mask_confidence_per_sample(preds)
    return 0.5 * (cls_confidence + mask_confidence)


def _split_dt_branches(dt_preds):
    if dt_preds is not None and dt_preds.dim() == 4 and dt_preds.shape[1] == 2:
        return [dt_preds[:, 0:1, ...], dt_preds[:, 1:2, ...]]
    return [dt_preds]


@torch.enable_grad()
def forward_and_adapt_cotta(x, model, optimizer, model_ema, model_anchor, model_state,
                            transform, mt_alpha=0.999, rst_m=0.01, ap=0.92, num_aug=32,
                            lambda_cls=1.0, lambda_mask=1.0,
                            lambda_att=1.0, lambda_corr=1.0, lambda_dual=1.0):
    # Student prediction at current weights.
    student_outputs = model(x)
    model_ema.train()
    model_anchor.eval()

    with torch.no_grad():
        # Anchor prediction decides whether strong augmentation should be used.
        # Confidence is the average of classification confidence and mean
        # pixel-mask confidence. Low confidence -> use augmentation-averaged
        # teacher prediction.
        anchor_outputs = model_anchor(x)
        anchor_confidence = prediction_confidence_per_sample(anchor_outputs)
        standard_ema_outputs = model_ema(x)

        outputs_emas = []
        to_aug = anchor_confidence.mean(0) < ap
        if to_aug:
            for _ in range(num_aug):
                outputs_emas.append(model_ema(transform(x)))

        if to_aug:
            teacher_outputs = _average_outputs(outputs_emas)
        else:
            teacher_outputs = standard_ema_outputs

    preds, dt_preds, cls_logits, att_maps, _ = _unpack_outputs(student_outputs)
    teacher_preds, _, teacher_cls_logits, _, _ = _unpack_outputs(teacher_outputs)

    # 1. CoTTA mask teacher-student consistency.
    # For 2-head models, cup and disk branches are distilled independently
    # and averaged so both segmentation heads contribute equally.
    mask_losses = []
    for student_branch, teacher_branch in zip(
            _split_segmentation_branches(preds),
            _split_segmentation_branches(teacher_preds.detach())):
        mask_losses.append(symmetric_softmax_entropy(student_branch, teacher_branch).mean())
    loss_mask = sum(mask_losses) / len(mask_losses)

    # 2. CoTTA classification teacher-student consistency.
    # CoTTA does not minimize raw entropy directly. The EMA/augmented teacher
    # provides a soft pseudo-label, and the student is trained to match it.
    loss_cls = symmetric_softmax_entropy(cls_logits, teacher_cls_logits.detach()).mean()

    # 3. Proposal: attention entropy minimization.
    # Encourage CLS-to-patch attention to become concentrated.
    last_att_maps = att_maps[-1]
    last_att_maps_cls = torch.mean(last_att_maps, 1)[:, 0, 1:]
    att_probs = last_att_maps_cls / (last_att_maps_cls.sum(dim=1, keepdim=True) + 1e-8)
    loss_att_entropy = -(att_probs * torch.log(att_probs + 1e-8)).sum(dim=1).mean(0)

    # 4. Proposal: attention-mask correlation.
    # Encourage foreground mask probability to overlap with CLS attention.
    corr_losses = []
    for branch_logits in _split_segmentation_branches(preds):
        branch_softmax = torch.softmax(branch_logits, dim=1)
        preds_fg = branch_softmax[:, 1, ...].unsqueeze(1)
        preds_resize = F.interpolate(preds_fg, size=(14, 14), mode='bilinear', align_corners=False)
        preds_resize = preds_resize.squeeze(1).view(branch_logits.shape[0], -1)
        fg = (att_probs*preds_resize).sum(dim=1)
        bg = (att_probs*(1-preds_resize)).sum(dim=1)
        lambda_weight = float(os.environ.get("CORR_FG_WEIGHT", "0.5"))
        corr_losses.append(- (lambda_weight * fg.mean(0) + (1 - lambda_weight) * bg.mean(0)))
    loss_correlation = sum(corr_losses) / len(corr_losses)

    # 5. Proposal: dual-task consistency.
    # Enforce consistency between distance-transform output and segmentation logits.
    pred_branches = _split_segmentation_branches(preds)
    dt_branches = _split_dt_branches(dt_preds)
    dual_losses = []
    if len(pred_branches) == len(dt_branches):
        for branch_logits, branch_dt in zip(pred_branches, dt_branches):
            if branch_dt is None:
                continue
            dis_to_mask = torch.sigmoid(-1500 * branch_dt)
            dual_losses.append(torch.mean((torch.cat((1 - dis_to_mask, dis_to_mask), 1) - branch_logits) ** 2))
    loss_dual = sum(dual_losses) / len(dual_losses) if dual_losses else preds.new_tensor(0.0)

    # Total objective: CoTTA consistency + GS-TransUNet proposal constraints.
    loss = (lambda_cls * loss_cls) + \
           (lambda_mask * loss_mask) + \
           (lambda_att * loss_att_entropy) + \
           (lambda_corr * loss_correlation) + \
           (lambda_dual * loss_dual)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    # Stochastic restore: randomly restore trainable weights back to their
    # original source-model values to reduce long-term drift.
    if rst_m > 0:
        for name, p in model.named_parameters():
            if not p.requires_grad or name not in model_state:
                continue
            mask = (torch.rand(p.shape, device=p.device) < rst_m).float()
            with torch.no_grad():
                p.data = model_state[name].to(p.device) * mask + p * (1.0 - mask)

    return teacher_outputs


def collect_params(model):
    params = []
    names = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            params.append(p)
            names.append(name)
    return params, names


def copy_model_and_optimizer(model, optimizer):
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    model_ema = deepcopy(model)
    model_anchor = deepcopy(model)
    for param in model_ema.parameters():
        param.detach_()
    for param in model_anchor.parameters():
        param.detach_()
    return model_state, optimizer_state, model_ema, model_anchor


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    with torch.inference_mode():
        model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model, norm_layer_types=None, keep_bn_stats=False):
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if norm_layer_types is None:
            # CoTTA original setting: enable all trainable weight/bias params.
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(True)
                if keep_bn_stats:
                    m.eval()  # keep source running stats; affine still trainable
                else:
                    m.track_running_stats = False
                    m.running_mean = None
                    m.running_var = None
            else:
                m.requires_grad_(True)
        else:
            # Optional lightweight setting: only adapt selected affine norm layers.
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
    assert is_training, "CoTTA needs train mode: call model.train()"
    param_grads = [p.requires_grad for p in model.parameters()]
    has_any_params = any(param_grads)
    assert has_any_params, "CoTTA needs params to update: check which require grad"


def setup_cotta_tta(model, lr=0.001, steps=1, episodic=False,
                    mt_alpha=0.999, rst_m=0.01, ap=0.92, num_aug=32,
                    image_size=224, lambda_cls=1.0, lambda_mask=1.0,
                    lambda_att=1.0, lambda_corr=1.0, lambda_dual=1.0,
                    optimizer_name='Adam', trainable_affine_layers=None):
    norm_layer_types = None
    if trainable_affine_layers is not None:
        norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)

    model = configure_model(model, norm_layer_types=norm_layer_types)
    params, param_names = collect_params(model)

    if optimizer_name.lower() == 'sgd':
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))

    tta_model = CoTTAAdapter(
        model=model,
        optimizer=optimizer,
        steps=steps,
        episodic=episodic,
        mt_alpha=mt_alpha,
        rst_m=rst_m,
        ap=ap,
        num_aug=num_aug,
        image_size=image_size,
        lambda_cls=lambda_cls,
        lambda_mask=lambda_mask,
        lambda_att=lambda_att,
        lambda_corr=lambda_corr,
        lambda_dual=lambda_dual,
    )
    return tta_model


setup_tta = setup_cotta_tta
