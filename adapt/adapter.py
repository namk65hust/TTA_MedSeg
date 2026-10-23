import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

# Running EMA of the CLS class-marginal over the test stream. Used by the optional
# information-maximization (anti-collapse) term in the classification loss. It
# persists across images/episodic resets on purpose (it tracks the prediction
# distribution, not model weights). Call reset_cls_marginal() to clear between runs.
_CLS_PROB_EMA = None


def reset_cls_marginal():
    global _CLS_PROB_EMA
    _CLS_PROB_EMA = None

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

class Adapter(nn.Module):
    """
    Test-time adaptation using Tent approach, minimizing entropy of predictions
    and attention maps, and their correlation.
    """
    def __init__(self, model, optimizer, steps=1, episodic=False,
                 lambda_cls=1.0, lambda_mask=1.0, lambda_att=1.0, lambda_corr=1.0, lambda_dual=1.0):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0, "tent requires >= 1 step(s) to forward and update"
        self.lambda_cls = lambda_cls
        self.lambda_mask = lambda_mask
        self.lambda_att = lambda_att
        self.lambda_corr = lambda_corr
        self.lambda_dual = lambda_dual
        self.episodic = episodic

        # note: if the model is never reset, like for continual adaptation,
        # then skipping the state copy would save memory
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()

        for _ in range(self.steps):
            preds, dt_preds, cls_logits, att_maps, ds_mask_logits = forward_and_adapt(
                x, self.model, self.optimizer,
                self.lambda_cls, self.lambda_mask, self.lambda_att, self.lambda_corr, self.lambda_dual
            )

        return preds, dt_preds, cls_logits, att_maps, ds_mask_logits

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


@torch.enable_grad()  # ensure grads in possible no grad context for testing
def forward_and_adapt(x, model, optimizer, lambda_cls=1.0, lambda_mask=1.0, lambda_att=1.0, lambda_corr=1.0, lambda_dual=1.0):
    """Forward and adapt model on batch of data.

    Measure entropy of the model prediction, take gradients, and update params.
    """
    # forward
    preds, dt_preds, cls_logits, att_maps, ds_mask_logits = model(x)

    # 1. Mask Probability Entropy Minimization (Segmentation Entropy)
    # Minimize the entropy across the class dimension (C) for the segmentation mask.
    # This forces the model to make highly confident pixel-wise predictions (close to 0 or 1).
    # Since preds_softmax is (B, C, H, W), we compute pixel-wise entropy and take the mean across all spatial pixels and the batch.
    # preds_softmax = torch.softmax(preds, 1) # (B, C, H, W)
    # loss_mask_entropy = -(preds_softmax * torch.log(preds_softmax + 1e-8)).sum(dim=1).mean()
    
    preds_softmax = torch.softmax(preds, dim=1)
    pixel_entropy = -(preds_softmax * torch.log(preds_softmax + 1e-8)).sum(dim=1)
    meps = 1e-8
    conf = preds_softmax.max(dim=1).values                 # (B,H,W) max prob
    certain_mask = (pixel_entropy < 0.5).detach()
    loss_mask_entropy = (pixel_entropy * certain_mask).sum() / (certain_mask.sum() + meps)
    # 2. Classification-head adaptation loss (env-gated via CLS_LOSS_MODE).
    #    "entropy" (default): original confidence-filtered entropy minimization —
    #        kept for backward-compat; only sharpens already-confident predictions,
    #        which reinforces the model's majority-class bias under domain shift.
    #    "consistency": augmentation-INVARIANCE. The flip/rot views of one image
    #        must give the same image-level class, so pull each view toward the
    #        sharpened, detached ensemble mean (a mean-teacher pseudo-target). This
    #        gives a non-vanishing gradient on a confident model and de-biases via
    #        the augmentation consensus instead of self-reinforcing.
    #    "consistency+entropy": both terms.
    #    Anti-collapse (ANY mode, opt-in via CLS_DIV_WEIGHT>0): information-
    #        maximization on an EMA of the class marginal over the test stream,
    #        penalising collapse to one class — important for imbalanced DDTI.
    #    NOTE: assumes the batch rows are augmented views of ONE image, which holds
    #    for this repo's multi-scale flip/rot TTA path (V=6 views per forward).
    global _CLS_PROB_EMA
    cls_prob = torch.softmax(cls_logits, dim=1)                       # (V, 2)
    entropy = softmax_entropy(cls_logits)                             # (V,)
    cls_loss_mode = os.environ.get("CLS_LOSS_MODE", "entropy")

    ent_mask = (entropy < 0.5).detach()
    loss_cls_ent = (entropy * ent_mask).sum() / (ent_mask.sum() + 1e-8)

    if cls_loss_mode == "entropy":
        loss_cls_entropy = loss_cls_ent
    else:
        cls_temp = float(os.environ.get("CLS_TEMP", "0.8"))
        p_bar = cls_prob.mean(dim=0, keepdim=True).detach()          # (1,2) ensemble teacher
        teacher = p_bar ** (1.0 / cls_temp)
        teacher = teacher / (teacher.sum(dim=1, keepdim=True) + 1e-8)  # sharpened target
        # soft reliability weight: downweight images whose ensemble is uncertain
        conf_w = torch.exp(-(-(p_bar * torch.log(p_bar + 1e-8)).sum(dim=1))).mean()
        ce_to_teacher = -(teacher * torch.log(cls_prob + 1e-8)).sum(dim=1).mean(0)
        loss_cls_consistency = conf_w * ce_to_teacher
        if cls_loss_mode == "consistency+entropy":
            loss_cls_entropy = loss_cls_consistency + loss_cls_ent
        else:
            loss_cls_entropy = loss_cls_consistency

    cls_div_weight = float(os.environ.get("CLS_DIV_WEIGHT", "0.0"))
    if cls_div_weight > 0.0:
        cur_marginal = cls_prob.mean(dim=0)                          # (2,) keeps grad
        ema = cur_marginal.detach() if _CLS_PROB_EMA is None else _CLS_PROB_EMA
        marg = 0.9 * ema + 0.1 * cur_marginal                        # grad flows via current term
        marg = marg / (marg.sum() + 1e-8)
        neg_marginal_entropy = (marg * torch.log(marg + 1e-8)).sum()  # minimise => maximise diversity
        loss_cls_entropy = loss_cls_entropy + cls_div_weight * neg_marginal_entropy
        _CLS_PROB_EMA = marg.detach()

    # 3. Attention Map Entropy Minimization
    # att_maps is a list of attention maps from different layers.
    # Usually we take the last layer attention map of the [CLS] token.
    # att_maps[-1] shape: (B, num_heads, num_tokens, num_tokens) or similar depending on implementation
    last_att_maps = att_maps[-1]
    # mean over heads, get cls token attention to all patches
    last_att_maps_cls = torch.mean(last_att_maps, 1)[:, 0, 1:] # B x 196 (assuming 14x14 patches = 196)
    # Normalize the attention map to be a probability distribution over patches
    att_probs = last_att_maps_cls / (last_att_maps_cls.sum(dim=1, keepdim=True) + 1e-8)
    loss_att_entropy = -(att_probs * torch.log(att_probs + 1e-8)).sum(dim=1).mean(0)

    # 4. Correlation Loss
    # We want the prediction mask (seg logits) to correlate with the attention map
    # Resize prediction to match attention map shape (14x14)
    # Get foreground prediction for correlation
    preds_fg = preds_softmax[:, 1, ...].unsqueeze(1) # (B, 1, H, W)
    preds_resize = torch.nn.functional.interpolate(preds_fg, size=(14, 14), mode='bilinear') # (B, 1, 14, 14)
    preds_resize = preds_resize.squeeze(1).view(x.shape[0], -1) # (B, 196)

    # Normalize preds
    # preds_resize = preds_resize / (preds_resize.sum(dim=1, keepdim=True) + 1e-8)

    # correlation loss (e.g. mean squared error or negative inner product)
    # as in engine.py: ac_loss = - (last_att_maps * preds_resize).sum()
    fg = (att_probs*preds_resize).sum(dim=1)
    bg = (att_probs*(1-preds_resize)).sum(dim=1)
    # loss_correlation  = - torch.log(fg/fg+bg+1e-8).mean(0) # try cosine/inner product correlation
    lambda_weight = float(os.environ.get("CORR_FG_WEIGHT", "1.0"))
    loss_correlation = - (lambda_weight * fg.mean(0) + (1 - lambda_weight) * bg.mean(0))
    # 5. Dual-task consistency loss (same spirit as engine.py)
    # Convert distance transform branch output to foreground probability and
    # enforce consistency with segmentation logits.
    dis_to_mask = torch.sigmoid(-1500 * dt_preds)
    loss_dual_consistency = torch.mean((torch.cat((1 - dis_to_mask, dis_to_mask), 1) - preds) ** 2)

    # 6. Deep-supervision consistency: pull the main seg (downsampled to token
    # resolution) into agreement with the coarse deep-supervision seg head.
    # Weight via LAMBDA_DS env var (like CORR_FG_WEIGHT); default 0.0 (off unless set).
    main_ds = F.interpolate(preds_softmax, size=ds_mask_logits.shape[-2:],
                            mode='bilinear', align_corners=False)
    loss_ds = F.mse_loss(torch.softmax(ds_mask_logits, 1), main_ds)
    lambda_ds = float(os.environ.get("LAMBDA_DS", "0.0"))

    # Total loss with lambda weights
    loss = (lambda_mask * loss_mask_entropy) + \
           (lambda_cls * loss_cls_entropy) + \
           (lambda_att * loss_att_entropy) + \
           (lambda_corr * loss_correlation) + \
           (lambda_dual * loss_dual_consistency) + \
           (lambda_ds * loss_ds)

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    return preds, dt_preds, cls_logits, att_maps, ds_mask_logits

def collect_params(model, norm_layer_types=(nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
    """Collect the affine scale + shift parameters from batch norms / layer norms.

    Walk the model's modules and collect all normalization parameters.
    Return the parameters and their names.
    """
    params = []
    names = []
    for nm, m in model.named_modules():
        if isinstance(m, norm_layer_types):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:  # weight is scale, bias is shift
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names


def copy_model_and_optimizer(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    # Use inference_mode instead of no_grad because test_tta monkey-patches
    # torch.no_grad during TTA validation.
    with torch.inference_mode():
        model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model, norm_layer_types=(nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm), keep_bn_stats=False):
    """Configure model for use with tent.

    keep_bn_stats=False (default, tent/AdaBN): BatchNorm uses TARGET BATCH statistics
    (track_running_stats off, running stats dropped) — recalibrates BN on the target.
    keep_bn_stats=True: KEEP the SOURCE BN running statistics (BN set to eval so they
    are used but not updated); only the BN affine weight/bias adapt by gradient. This
    avoids the BN-stat recalibration that over-adapts near-saturated transfers.
    """
    # train mode, because tent optimizes the model to minimize entropy
    model.train()
    # disable grad, to (re-)enable only what tent updates
    model.requires_grad_(False)
    # configure norm for tent updates: enable grad + force batch statisics
    for m in model.modules():
        if isinstance(m, norm_layer_types):
            m.requires_grad_(True)
            if isinstance(m, nn.BatchNorm2d):
                if keep_bn_stats:
                    # keep source running stats; affine still trainable (eval => stats used, not updated)
                    m.eval()
                else:
                    # force use of batch stats in train and eval modes
                    m.track_running_stats = False
                    m.running_mean = None
                    m.running_var = None
    return model


def check_model(model):
    """Check model for compatability with tent."""
    is_training = model.training
    assert is_training, "tent needs train mode: call model.train()"
    param_grads = [p.requires_grad for p in model.parameters()]
    has_any_params = any(param_grads)
    has_all_params = all(param_grads)
    assert has_any_params, "tent needs params to update: " \
                           "check which require grad"
    assert not has_all_params, "tent should not update all params: " \
                               "check which require grad"
    has_norm = any([isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)) for m in model.modules()])
    assert has_norm, "tent needs normalization for its optimization"

def setup_tta(model, lr=0.001, steps=1, episodic=False,
              lambda_cls=1.0, lambda_mask=1.0, lambda_att=1.0, lambda_corr=1.0, lambda_dual=1.0, trainable_affine_layers=None):
    """Set up the TTA wrapper."""
    norm_layer_types = resolve_affine_layer_types(trainable_affine_layers)
    model = configure_model(model, norm_layer_types=norm_layer_types)
    params, param_names = collect_params(model, norm_layer_types=norm_layer_types)
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    tta_model = Adapter(model, optimizer, steps=steps, episodic=episodic,
                          lambda_cls=lambda_cls, lambda_mask=lambda_mask,
                          lambda_att=lambda_att, lambda_corr=lambda_corr, lambda_dual=lambda_dual)
    return tta_model
