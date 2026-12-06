"""Build the TransUNet configuration shared by all three stages."""
from copy import deepcopy
import logging

import numpy as np

from model.networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg, VisionTransformer as ViT_seg


def build_config(args):
    cfg = deepcopy(CONFIGS_ViT_seg[args.vit_name])
    cfg.n_classes = args.output_class
    cfg.n_skip = args.n_skip
    if args.vit_name.find('R50') != -1:
        cfg.patches.grid = (int(args.w / args.vit_patches_size), int(args.h / args.vit_patches_size))
    return cfg


def build_model(args, device="cuda"):
    config_vit = build_config(args)
    if args.pretrained_npz:
        config_vit.pretrained_path = args.pretrained_npz
    model = ViT_seg(config_vit, img_size=args.w, num_classes=config_vit.n_classes).to(device)
    if args.load_imagenet_pretrain:
        logging.info('Loading pretrained weights from {}'.format(config_vit.pretrained_path))
        model.load_from(weights=np.load(config_vit.pretrained_path))
        logging.info('Load Pre-trained Model Finish!')
    return model
