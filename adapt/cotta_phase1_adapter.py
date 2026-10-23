"""Original CoTTA (Wang et al., CVPR 2022) for the PHASE-1 plain segmentation model.

Continual test-time adaptation: an EMA teacher provides soft pseudo-labels; when
the frozen source ANCHOR is unconfident on an image, the teacher prediction is
averaged over `num_aug` random augmentations (augmentation-averaged pseudo-label).
The student minimises a symmetric soft cross-entropy to the teacher, then a
fraction `rst_m` of adapted weights are stochastically restored to the source
model (drift control). No proposal/MT losses — unpacks the model's single seg
tensor (out[0] if a tuple). Reuses the augmentation, EMA and restore helpers from
cotta_adapter.py. To match the proposal's protocol we restrict the trainable set
to the selected norm affine layers (pass trainable_affine_layers=['bn']); the
canonical CoTTA all-parameters mode is available by passing None.
"""
import torch
import torch.nn as nn

from adapt.cotta_adapter import (
    resolve_affine_layer_types, get_tta_transforms, update_ema_variables,
    symmetric_softmax_entropy, mask_confidence_per_sample,
    copy_model_and_optimizer, load_model_and_optimizer, configure_model, collect_params,
)


def _seg(out):
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.enable_grad()
def forward_and_adapt_cotta(x, model, optimizer, model_ema, model_anchor, model_state,
                            transform, mt_alpha, rst_m, ap, num_aug, keep_bn_stats=False):
    student_preds = _seg(model(x))
    if not keep_bn_stats:
        model_ema.train()   # teacher uses target-batch stats (original CoTTA)
    # when keep_bn_stats: leave teacher's BN in eval (source stats), matching the student
    model_anchor.eval()

    with torch.no_grad():
        anchor_preds = _seg(model_anchor(x))
        anchor_confidence = mask_confidence_per_sample(anchor_preds)
        standard_ema_preds = _seg(model_ema(x))
        to_aug = anchor_confidence.mean(0) < ap
        if to_aug:
            aug_preds = [_seg(model_ema(transform(x))) for _ in range(num_aug)]
            teacher_preds = torch.stack(aug_preds).mean(0)
        else:
            teacher_preds = standard_ema_preds

    loss = symmetric_softmax_entropy(student_preds, teacher_preds.detach()).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    # Stochastic restore: randomly reset a fraction of trainable weights to source.
    if rst_m > 0:
        for name, p in model.named_parameters():
            if not p.requires_grad or name not in model_state:
                continue
            mask = (torch.rand(p.shape, device=p.device) < rst_m).float()
            with torch.no_grad():
                p.data = model_state[name].to(p.device) * mask + p * (1.0 - mask)

    return teacher_preds


class CoTTAPhase1Adapter(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=True,
                 mt_alpha=0.999, rst_m=0.01, ap=0.92, num_aug=4, image_size=224,
                 keep_bn_stats=False):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0
        self.episodic = episodic
        self.mt = mt_alpha
        self.rst = rst_m
        self.ap = ap
        self.num_aug = num_aug
        self.keep_bn_stats = keep_bn_stats
        self.transform = get_tta_transforms(image_size=image_size)
        self.model_state, self.optimizer_state, self.model_ema, self.model_anchor = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        preds = None
        for _ in range(self.steps):
            preds = forward_and_adapt_cotta(
                x, self.model, self.optimizer, self.model_ema, self.model_anchor,
                self.model_state, self.transform, self.mt, self.rst, self.ap, self.num_aug,
                keep_bn_stats=self.keep_bn_stats)
            self.model_ema = update_ema_variables(self.model_ema, self.model, self.mt)
        return preds

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
        self.model_state, self.optimizer_state, self.model_ema, self.model_anchor = \
            copy_model_and_optimizer(self.model, self.optimizer)


def setup_tta(model, lr=1e-4, steps=1, episodic=True, trainable_affine_layers=None,
              keep_bn_stats=False,
              mt_alpha=0.999, rst_m=0.01, ap=0.92, num_aug=4, image_size=224,
              lambda_cls=None, lambda_mask=None, lambda_att=None, lambda_corr=None, lambda_dual=None):
    """Set up the phase-1 CoTTA wrapper. trainable_affine_layers restricts adaptation
    to the given norm types (e.g. ['bn']); pass None for canonical all-params CoTTA.
    Extra lambda_* kwargs are accepted for signature compatibility and ignored."""
    norm_layer_types = None
    if trainable_affine_layers is not None:
        norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types, keep_bn_stats=keep_bn_stats)
    params, _ = collect_params(model)
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    return CoTTAPhase1Adapter(model, optimizer, steps=steps, episodic=episodic,
                              mt_alpha=mt_alpha, rst_m=rst_m, ap=ap, num_aug=num_aug, image_size=image_size,
                              keep_bn_stats=keep_bn_stats)
