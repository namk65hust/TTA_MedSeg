"""Build the repository's baseline adapters from their source-trained checkpoints."""
import os

import torch

from adapt.normalization import configure_model
from model.backbone import build_config
from model.networks.deynet import DeYTransUNet
from model.networks.deynet_unet import DeYUNet
from model.networks.energy_model import ShapeEnergyModel
from model.networks.shapedict_transunet import ShapeDictTransUNet
from model.networks.shapedict_unet import ShapeDictUNet
from utils.source_checkpoint import read_state

from .detta import DeTTAPhase1Adapter
from .grata import GraTaPhase1Adapter
from .ptea import PTEAPhase1Adapter
from .sar import SAM, SARPhase1Adapter
from .shapemoment import ShapeMomentPhase1Adapter
from .tasd import ShapeDictPhase1Adapter
from .tent import TentPhase1Adapter


METHODS = ('tent', 'sar', 'shapemoment', 'tasd', 'detta', 'grata', 'ptea')


def build_baseline(args, base, device, affine_layers):
    method = args.method
    is_unet = args.arch == 'unet'
    model = base
    state = read_state(args.checkpoint)
    if method == 'detta':
        model = DeYUNet(base) if is_unet else DeYTransUNet(base, build_config(args))
    elif method == 'tasd':
        if 'D' not in state:
            raise ValueError('TASD requires a trained shape-dictionary checkpoint containing buffer D')
        wrapper = ShapeDictUNet if is_unet else ShapeDictTransUNet
        model = wrapper(base, state['D'])
    model.load_state_dict(state, strict=True)
    del state
    model.to(device)
    params = configure_model(model, affine_layers, keep_bn_stats=False)
    kwargs = dict(steps=args.steps, episodic=True)

    if method == 'sar':
        opt = SAM(params, torch.optim.SGD, lr=args.lr, momentum=0.9)
        return SARPhase1Adapter(model, opt, **kwargs)

    opt = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.999))
    if method == 'tent':
        return TentPhase1Adapter(model, opt, **kwargs)
    if method == 'shapemoment':
        return ShapeMomentPhase1Adapter(model, opt, **kwargs)
    if method == 'grata':
        return GraTaPhase1Adapter(model, opt, params, init_lr=args.lr, **kwargs)
    if method == 'detta':
        return DeTTAPhase1Adapter(model, opt, **kwargs,
                                  num_aug=int(os.getenv('DETTA_K', '2')),
                                  mask_ratio=float(os.getenv('DETTA_MASK_RATIO', '0.1')),
                                  mask_window=int(os.getenv('DETTA_MASK_WINDOW', '5')))
    if method == 'tasd':
        kwargs['episodic'] = not (args.arch == 'transunet' and args.data == 'mmwhs_mr3d')
        return ShapeDictPhase1Adapter(model, opt, **kwargs)
    if method == 'ptea':
        energy = ShapeEnergyModel(patch_size=args.energy_patch_size)
        energy.load_state_dict(read_state(args.energy_checkpoint), strict=True)
        return PTEAPhase1Adapter(model, energy.to(device), opt, **kwargs)
    raise ValueError(f'Unknown baseline: {method}')
