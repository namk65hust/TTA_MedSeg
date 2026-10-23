import random
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn

sys.path.append('./model')
sys.path.append('./model/networks')

from __main__ import args
from networks.vit_seg_modeling_mt_ext import CONFIGS as CONFIGS_ViT_seg
from networks.vit_seg_modeling_mt_ext import VisionTransformer as ViT_seg


if not args.deterministic:
    cudnn.benchmark = True
    cudnn.deterministic = False
else:
    cudnn.benchmark = False
    cudnn.deterministic = True

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)

config_vit = CONFIGS_ViT_seg[args.vit_name]
config_vit.n_classes = args.output_class
config_vit.n_skip = args.n_skip
if args.pretrained_npz:
    config_vit.pretrained_path = args.pretrained_npz
if args.vit_name.find('R50') != -1:
    config_vit.patches.grid = (int(args.w / args.vit_patches_size), int(args.h / args.vit_patches_size))

net = ViT_seg(config_vit, img_size=args.w, num_classes=config_vit.n_classes, vis=True).cuda()
if args.load_imagenet_pretrain:
    print('Loading ImageNet pretrained weights from {}'.format(config_vit.pretrained_path))
    net.load_from(weights=np.load(config_vit.pretrained_path))
    print('Load ImageNet Pre-trained Model Finish!')
