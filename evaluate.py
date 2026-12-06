"""Run test-time adaptation on a target segmentation dataset."""
import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from adapt.baselines.setup import METHODS, build_baseline
from adapt.descriptor_gate import build_gate
from adapt.propose import StructuralAdapter
from dataset import get_data
from model.networks.prep_transunet import PrepTransUNet
from model.networks.prep_unet import PrepUNet
from model.networks.unet import ResNet50UNet
from train_prep import infer_is_rgb
from model.backbone import build_config, build_model
from utils.runtime import set_seed, setup_logger
from utils.global_descriptors import resolve_active
from utils.paths import add_data_paths
from utils.validate import val_mode_seg_multi_scale_transunet
from utils.volume_metrics import compute_and_log_3d_metrics


VOLUMES = ('3d-ircadb', 'mmwhs_ct3d', 'mmwhs_mr3d')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('propose', *METHODS), default='propose')
    parser.add_argument('--energy_checkpoint', type=Path, help='Source-trained energy model for PTEA')
    parser.add_argument('--energy_patch_size', type=int, default=14)
    parser.add_argument('--arch', choices=['transunet', 'unet'], default='transunet')
    parser.add_argument('--data', choices=['ph2', 'ddti', 'montgomery', 'glas', *VOLUMES], required=True)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output_dir', required=True, type=Path)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--lr', type=float, help='Override the target adaptation learning rate')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--descriptors', help='Comma-separated names used during preparation')
    parser.add_argument('--gdm_dim', type=int, default=256)
    parser.add_argument('--vit_name', default='R50-ViT-B_16')
    parser.add_argument('--n_skip', type=int, default=3)
    add_data_paths(parser)
    parser.set_defaults(w=224, h=224, output_class=2, vit_patches_size=16,
                        pretrained_npz=None, load_imagenet_pretrain=False, ircad_liver_only=False)
    args = parser.parse_args()
    if args.method == 'ptea' and args.energy_checkpoint is None:
        parser.error('ptea requires --energy_checkpoint')
    if args.method != 'ptea' and args.energy_checkpoint is not None:
        parser.error('--energy_checkpoint applies only to ptea')
    two_dimensional = args.data not in VOLUMES
    lr, steps = 1e-5, 5
    if args.method == 'grata' and two_dimensional:
        steps = 1
        if args.arch == 'unet':
            lr = 1e-4
    elif args.method == 'ptea' and args.arch == 'unet' and two_dimensional:
        lr, steps = 1e-2, 10
    elif args.method == 'propose' and args.arch == 'unet' and args.data in ('ddti', 'glas', 'montgomery'):
        lr = 1e-4
    args.lr = lr if args.lr is None else args.lr
    args.steps = steps if args.steps is None else args.steps
    if args.steps < 1 or (args.lr is not None and args.lr <= 0):
        parser.error('--steps and --lr must be positive')
    return args


def evaluate(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    is_unet = args.arch == 'unet'
    base = ResNet50UNet(pretrained=False) if is_unet else build_model(args, device)
    affine = ['bn'] if is_unet else ['ln', 'gn']
    if args.method == 'propose':
        active = resolve_active(args.descriptors)
        options = dict(active_descriptors=active, gdm_trunk_dim=args.gdm_dim)
        model = PrepUNet(base, **options) if is_unet else PrepTransUNet(base, build_config(args), **options)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint.get('model', checkpoint), strict=True)
        gate = build_gate(checkpoint)
        del checkpoint
        adapter = StructuralAdapter(model.to(device), gate, affine_layers=affine,
                                    is_rgb=infer_is_rgb(args.data), lr=args.lr, steps=args.steps, active=active,
                                    keep_bn_stats=is_unet and args.data == 'ph2')
    else:
        adapter = build_baseline(args, base, device, affine)
    loader = get_data(args)['testloader']
    setup_logger(args.output_dir)
    logging.info('Method=%s target=%s backbone=%s lr=%g steps=%d device=%s',
                 args.method, args.data, args.arch, args.lr, args.steps, device)
    volumes = {} if args.data in VOLUMES else None
    metrics = val_mode_seg_multi_scale_transunet(args, loader, adapter, args.output_dir,
                                                 visualize=False, collect_preds=volumes)
    for name, values in zip(('Accuracy', 'Dice', 'Sensitivity', 'Specificity', 'Jaccard'), metrics):
        logging.info('%s %.4f', name, np.mean(values))
    if volumes is not None:
        compute_and_log_3d_metrics(volumes, args, logging, args.method)


if __name__ == '__main__':
    evaluate(parse_args())
