"""Phase-1 segmentation training with a pretrained ResNet50-UNet.

Same recipe as the TransUNet Phase-1 (loss = 0.5*CE + 0.5*Dice, SGD + poly LR),
but with a ResNet50-UNet (ImageNet-pretrained encoder). Trains on a source dataset
and writes checkpoints to history/UNET/<data>/ (best_model.pth + last_epoch_N.pth),
so the four source models live under one folder history/UNET/.

Usage (one dataset):
  CUDA_VISIBLE_DEVICES=0 python train_unet.py --data isic --epoch 80
"""
import argparse
import logging
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from torch.nn.modules.loss import CrossEntropyLoss

from dataset import get_data
from utils.runtime import random_resize
from utils.validate import val_mode_seg
from train_transunet import set_seed, ROOT_DIR, MODEL_DIR, DiceLoss
from utils.paths import data_path

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)
from networks.unet import ResNet50UNet


def supervised_loaders(args):
    """Fully-supervised source loaders. ISIC's get_data is semi-supervised (half the
    batch is an all-ones dummy mask), so build a clean labeled ISIC loader; the other
    datasets are already fully supervised in get_data."""
    if 'isic' in args.data.lower():
        import dataset as ds
        train_ds = ConcatDataset([
            ds.MyDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h), split='train'),
            ds.MyDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h), split='test'),
        ])
        val_ds = ds.MyValDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h))
        train = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                           num_workers=args.num_workers, pin_memory=True)
        val = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        return train, val
    loaders = get_data(args)
    return loaders['trainloader'], loaders['valloader']


def train(args):
    set_seed(args.seed, deterministic=bool(args.deterministic))
    snapshot_path = os.path.join(ROOT_DIR, 'history', 'UNET', args.data)
    os.makedirs(snapshot_path, exist_ok=True)
    logging.basicConfig(filename=os.path.join(snapshot_path, 'log.txt'), level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('Phase-1 ResNet50-UNet (pretrained encoder) on {} -> {}'.format(args.data, snapshot_path))

    trainloader, valloader = supervised_loaders(args)
    logging.info('train batches: {}, val samples: {}'.format(len(trainloader), len(valloader.dataset)))

    model = ResNet50UNet(n_classes=args.output_class, pretrained=bool(args.pretrained)).cuda()
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(args.output_class)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.base_lr,
                                momentum=args.momentum, weight_decay=args.weight_decay)

    iter_num = 0
    max_iterations = args.epoch * len(trainloader)
    best_val = 0.0
    for epoch in range(args.epoch):
        model.train()
        for batch in trainloader:
            images, labels, _ = batch
            images = images.cuda(non_blocking=True).float()
            labels = labels.cuda(non_blocking=True).long()
            images, labels = random_resize(args, images, labels)
            labels = labels.long()

            outputs = model(images)
            loss_ce = ce_loss(outputs, labels)
            loss_dice = dice_loss(outputs, labels, softmax=True)
            loss = 0.5 * loss_ce + 0.5 * loss_dice

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            lr = args.base_lr * (1.0 - iter_num / max(max_iterations, 1)) ** args.power
            for pg in optimizer.param_groups:
                pg['lr'] = lr
            iter_num += 1
            if iter_num % args.print_interval == 0:
                logging.info('iter {} : loss {:.5f} (ce {:.5f}, dice {:.5f})'.format(
                    iter_num, loss.item(), loss_ce.item(), loss_dice.item()))

        if (epoch + 1) % args.val_interval == 0 or epoch == args.epoch - 1:
            vm = val_mode_seg(valloader, model, os.path.join(snapshot_path, 'val'), epoch + 1)
            val_dice = float(np.mean(vm[1]))
            logging.info('epoch {} val dice: {:.5f}'.format(epoch + 1, val_dice))
            if val_dice > best_val:
                best_val = val_dice
                torch.save(model.state_dict(), os.path.join(snapshot_path, 'best_model.pth'))
                logging.info('saved best_model.pth (dice {:.5f})'.format(val_dice))
        if (epoch + 1) % args.save_interval == 0 or epoch == args.epoch - 1:
            torch.save(model.state_dict(), os.path.join(snapshot_path, 'last_epoch_{}.pth'.format(epoch + 1)))

    logging.info('UNet Phase-1 finished on {}. best val dice {:.5f}'.format(args.data, best_val))


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, required=True, choices=['isic', 'tn3k', 'shenzhen', 'crag', 'mmwhs_mr', 'mmwhs_ct', 'mmwhs_ctsrc', 'lits'])
    p.add_argument('--mmwhs_root', type=str, default=data_path('MMWHS/npy'))
    p.add_argument('--random_resize', action='store_true')
    p.add_argument('--isic_root', type=str, default=data_path('GSTransUNet/ISIC2017'))
    p.add_argument('--tn3k_root', type=str, default=data_path('GSTransUNet/Ultrasound/TN3K/tn3k'))
    p.add_argument('--crag_root', type=str, default=data_path('Pathology/CRAG'))
    p.add_argument('--shenzhen_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Shenzhen'))
    p.add_argument('--lits_root', type=str, default=data_path('GSTransUNet/LITS'))
    p.add_argument('--ircad_root', type=str, default=data_path('GSTransUNet/3D-IRCADB'))
    p.add_argument('--lits_val_mod', type=int, default=10)
    p.add_argument('--lits_empty_frac', type=float, default=0.2)
    p.add_argument('--lits_mask', type=str, default='liver')
    p.add_argument('--sz_val_mod', type=int, default=10)
    p.add_argument('--w', type=int, default=224)
    p.add_argument('--h', type=int, default=224)
    p.add_argument('--base_lr', type=float, default=0.01)
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--power', type=float, default=0.9)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--output_class', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--epoch', type=int, default=80)
    p.add_argument('--pretrained', type=int, default=1)
    p.add_argument('--deterministic', type=int, default=1)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--print_interval', type=int, default=20)
    p.add_argument('--val_interval', type=int, default=5)
    p.add_argument('--save_interval', type=int, default=40)
    return p.parse_args()


if __name__ == '__main__':
    train(get_args())
