"""Configure normalization affine parameters for episodic updates."""
from torch import nn


def configure_model(model, affine_layers, keep_bn_stats):
    kinds = {'bn': nn.BatchNorm2d, 'gn': nn.GroupNorm, 'ln': nn.LayerNorm}
    norm_types = tuple(kinds[name] for name in affine_layers)
    model.train().requires_grad_(False)
    params = []
    for name, layer in model.named_modules():
        if not isinstance(layer, norm_types):
            continue
        if isinstance(layer, nn.BatchNorm2d):
            if keep_bn_stats:
                layer.eval()
            else:
                layer.track_running_stats = False
                layer.running_mean = layer.running_var = None
        if 'gdm' not in name.split('.'):
            for key, param in layer.named_parameters(recurse=False):
                if key in ('weight', 'bias'):
                    params.append(param.requires_grad_(True))
    return params
