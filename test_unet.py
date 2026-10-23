"""Cross-domain (no-adaptation) evaluation of a Phase-1 ResNet50-UNet on a target.

Loads a trained UNet source checkpoint (history/UNET/<src>/last_epoch_80.pth) and
evaluates it on a target test set with the same 3-scale + 6-view flip/rot protocol
used everywhere else (val_mode_seg_multi_scale_transunet; the UNet returns plain
seg logits so the generic evaluator handles it). No adaptation, no target labels
used except for the final Dice/Jaccard scoring.

Usage:
  python test_unet.py --checkpoint history/UNET/isic/last_epoch_80.pth --data ph2 \
      --exp_name UNET/noadapt_isic_to_ph2 --no_visualize
"""
import argparse
import logging
import os
import sys

import numpy as np
import torch

from dataset import get_data
from utils.validate import val_mode_seg_multi_scale_transunet
from train_transunet import set_seed, ROOT_DIR, MODEL_DIR
from utils.paths import data_path

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)
from networks.unet import ResNet50UNet


def load_ckpt(model, path):
    ckpt = torch.load(path, map_location='cpu')
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        ckpt = ckpt['model']
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    logging.info('Loaded UNet checkpoint {} (missing {}, unexpected {})'.format(
        path, len(missing), len(unexpected)))


def main(args):
    snapshot = os.path.join(ROOT_DIR, 'history', args.exp_name)
    os.makedirs(snapshot, exist_ok=True)
    logging.basicConfig(filename=os.path.join(snapshot, 'tta_test_log.txt'), level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('UNet Phase-1 NO-ADAPT eval on {} (ckpt {})'.format(args.data, args.checkpoint))
    set_seed(args.seed, deterministic=bool(args.deterministic))

    testloader = get_data(args)['testloader']
    logging.info('Test samples: {}'.format(len(testloader.dataset)))

    model = ResNet50UNet(n_classes=args.output_class, pretrained=False).cuda()
    load_ckpt(model, args.checkpoint)
    model.eval()

    metrics = val_mode_seg_multi_scale_transunet(
        args, testloader, model, snapshot, visualize=not args.no_visualize)
    acc, dice, sen, spe, jac = metrics[0], metrics[1], metrics[2], metrics[3], metrics[4]
    logging.info('UNET-NOADAPT {} -> Dice {:.4f} | JAC {:.4f} | ACC {:.4f} | SEN {:.4f} | SPE {:.4f}'.format(
        args.data, float(np.mean(dice)), float(np.mean(jac)),
        float(np.mean(acc)), float(np.mean(sen)), float(np.mean(spe))))
    logging.info('Testing process completed.')


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--data', type=str, required=True)
    p.add_argument('--exp_name', type=str, required=True)
    p.add_argument('--no_visualize', action='store_true')
    p.add_argument('--ph2_root', type=str, default=data_path('GSTransUNet/PH2/PH2Dataset'))
    p.add_argument('--ddti_root', type=str, default=data_path('GSTransUNet/Ultrasound/DDTI/2_preprocessed_data/stage1'))
    p.add_argument('--montgomery_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Montgomery'))
    p.add_argument('--glas_root', type=str, default=data_path('Pathology/GlaS/Warwick_QU_Dataset'))
    p.add_argument('--tn3k_root', type=str, default=data_path('GSTransUNet/Ultrasound/TN3K/tn3k'))
    p.add_argument('--isic_root', type=str, default=data_path('GSTransUNet/ISIC2017'))
    p.add_argument('--shenzhen_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Shenzhen'))
    p.add_argument('--mmwhs_root', type=str, default=data_path('MMWHS/npy'))
    p.add_argument('--crag_root', type=str, default=data_path('Pathology/CRAG'))
    p.add_argument('--glas_split', type=str, default='all')
    p.add_argument('--fold', type=int, default=None)
    p.add_argument('--ph2_test', action='store_true')
    p.add_argument('--w', type=int, default=224)
    p.add_argument('--h', type=int, default=224)
    p.add_argument('--output_class', type=int, default=2)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--deterministic', type=int, default=1)
    p.add_argument('--seed', type=int, default=1234)
    return p.parse_args()


if __name__ == '__main__':
    main(get_args())
