import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from dataset import get_data
from utils.validate import val_mode_seg_multi_scale_transunet
from utils.paths import data_path, vit_npz_path


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        checkpoint = checkpoint['state_dict']

    target_model = model.module if isinstance(model, nn.DataParallel) else model
    model_state = target_model.state_dict()
    filtered = {}
    skipped = []
    for key, value in checkpoint.items():
        clean_key = key[7:] if key.startswith('module.') else key
        if clean_key in model_state and tuple(model_state[clean_key].shape) == tuple(value.shape):
            filtered[clean_key] = value
        else:
            skipped.append(clean_key)

    missing, unexpected = target_model.load_state_dict(filtered, strict=False)
    print(f'Loaded tensors: {len(filtered)}')
    print(f'Skipped tensors: {len(skipped)}')
    if missing:
        print('Missing tensors:', ', '.join(list(missing)[:20]))
    if unexpected:
        print('Unexpected tensors:', ', '.join(list(unexpected)[:20]))


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--ph2_root', type=str, default=data_path('GSTransUNet/PH2/PH2Dataset'))
    parser.add_argument('--ddti_root', type=str, default=data_path('GSTransUNet/Ultrasound/DDTI/2_preprocessed_data/stage1'))
    parser.add_argument('--crag_root', type=str, default=data_path('Pathology/CRAG'))
    parser.add_argument('--glas_root', type=str, default=data_path('Pathology/GlaS/Warwick_QU_Dataset'))
    parser.add_argument('--output_dir', type=str, default='./history/ph2_transunet_eval')
    parser.add_argument('--data', type=str, default='ph2')
    parser.add_argument('--w', type=int, default=224)
    parser.add_argument('--h', type=int, default=224)
    parser.add_argument('--output_class', type=int, default=2)
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--deterministic', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--n_skip', type=int, default=3)
    parser.add_argument('--vit_name', type=str, default='R50-ViT-B_16')
    parser.add_argument('--vit_patches_size', type=int, default=16)
    parser.add_argument('--pretrained_npz', type=str, default=vit_npz_path())
    parser.add_argument('--load_imagenet_pretrain', action='store_true', default=False)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--fold', type=int, default=None)
    parser.add_argument('--no_visualize', action='store_true')
    return parser.parse_args()


def main():
    args = get_args()
    from train_transunet import build_model, set_seed
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required because train_transunet.build_model() creates the model on CUDA.')

    set_seed(args.seed, deterministic=bool(args.deterministic))
    os.makedirs(args.output_dir, exist_ok=True)

    loaders = get_data(args)
    testloader = loaders['testloader']
    data_name = args.data.upper()
    print(f'{data_name} samples:', len(testloader.dataset))

    model = build_model(args)
    load_checkpoint(model, args.checkpoint)

    tacc, tdice, tsen, tspe, tjac_score, total_acc, m_acc, s_acc, dic = val_mode_seg_multi_scale_transunet(
        args,
        testloader,
        model,
        args.output_dir,
        visualize=not args.no_visualize,
    )

    print(f'{data_name} segmentation metrics:')
    print('tacc={:.6f}, tdice={:.6f}, tsensitivity={:.6f}, tspecifity={:.6f}, tjac={:.6f}'.format(
        np.nanmean(tacc), np.nanmean(tdice), np.nanmean(tsen), np.nanmean(tspe), np.nanmean(tjac_score)
    ))
    print('classification metrics: total_acc={}, m_acc={}, s_acc={}, dic={}'.format(total_acc, m_acc, s_acc, dic))


if __name__ == '__main__':
    main()
