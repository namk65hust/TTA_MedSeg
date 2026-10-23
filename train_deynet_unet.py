"""Denoising-training of DeY-UNet (the source-side step of DeTTA, UNet track).

UNet counterpart of train_deynet.py. Bootstraps from an existing phase-1
ResNet50-UNet checkpoint (history/UNET/<src>/last_epoch_80.pth): loads it into the
shared encoder + segmentation decoder + head, attaches a fresh Noise2Void
denoising decoder, and jointly fine-tunes `L_seg + w(t)*L_de` on the source domain.
Produces `history/UNET/deynet_<src>/deynet_last_<epoch>.pth` (a full DeYUNet
state_dict), later consumed by `adapt/test_tta.py --adapter detta_phase1 --arch unet`.

Uses the same clean supervised ISIC loader as train_unet.py/train_prep_unet.py
(get_data('isic') is semi-supervised with dummy masks, which would corrupt L_seg).
Reference DeY-Net knobs kept: Adam lr 1e-4, N2V mask ratio 0.1, Gaussian ramp on w(t).
"""
import argparse
import logging
import math
import os
import sys

import numpy as np
import torch
from torch.nn.modules.loss import CrossEntropyLoss

from dataset import get_data
from utils.runtime import random_resize
from utils.validate import val_mode_seg
from train_transunet import set_seed, ROOT_DIR, MODEL_DIR, DiceLoss
from train_prep_unet import supervised_loaders, load_unet_stage1
from utils.paths import data_path

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)
from networks.unet import ResNet50UNet
from networks.deynet_unet import DeYUNet
from networks.deynet import n2v_mask, denoise_loss


class _SegOnly(torch.nn.Module):
    """Expose DeYUNet's seg branch as a plain-tensor model for val_mode_seg."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        seg, _ = self.model(x, want_seg=True, want_denoise=False)
        return seg


def _denoise_weight(epoch, max_w, ramp_epochs):
    """Gaussian ramp-up of the unsupervised denoising weight (as in DeY-Net)."""
    if ramp_epochs <= 0:
        return max_w
    t = min(1.0, float(epoch) / float(ramp_epochs))
    return max_w * math.exp(-5.0 * (1.0 - t) ** 2)


def train(args):
    set_seed(args.seed, deterministic=bool(args.deterministic))
    snapshot_path = os.path.join(ROOT_DIR, 'history', 'UNET', 'deynet_{}'.format(args.data))
    os.makedirs(snapshot_path, exist_ok=True)
    logging.basicConfig(filename=os.path.join(snapshot_path, 'log.txt'), level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('DeY-UNet denoising training on {} (bootstrap from {})'.format(args.data, args.stage1_pth))

    trainloader, valloader = supervised_loaders(args)
    logging.info('train batches: {}, val samples: {}'.format(len(trainloader), len(valloader.dataset)))

    base = ResNet50UNet(n_classes=args.output_class, pretrained=(not args.stage1_pth)).cuda()
    if args.stage1_pth:
        load_unet_stage1(base, args.stage1_pth)
    model = DeYUNet(base, recon_channels=3).cuda()

    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(args.output_class)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.base_lr, betas=(0.9, 0.99))

    iter_num = 0
    best_val_dice = 0.0
    for epoch in range(args.epoch):
        model.train()
        w_de = _denoise_weight(epoch, args.lambda_de, args.de_ramp_epochs)
        for batch in trainloader:
            images, labels = batch[0], batch[1]
            images = images.cuda(non_blocking=True).float()
            labels = labels.cuda(non_blocking=True).long()
            images, labels = random_resize(args, images, labels)
            labels = labels.long()

            clean = DeYUNet._to3(images)                      # 3-ch reconstruction target
            corrupted, mask = n2v_mask(clean, ratio=args.mask_ratio, window=args.mask_window)

            # DeY-Net feeds the MASKED input to BOTH heads (seg trained robust to
            # N2V masking, matching how DeTTA predicts on masked inputs at test time).
            seg, recon = model(corrupted, want_seg=True, want_denoise=True)
            loss_ce = ce_loss(seg, labels)
            loss_dice = dice_loss(seg, labels, softmax=True)
            loss_seg = 0.5 * loss_ce + 0.5 * loss_dice
            loss_de = denoise_loss(recon, clean, mask)
            loss = loss_seg + w_de * loss_de

            if torch.isnan(loss):
                logging.info('iter {}: NaN loss, skipping'.format(iter_num))
                optimizer.zero_grad()
                continue

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            iter_num += 1
            if iter_num % args.print_interval == 0:
                logging.info('iter {} : loss {:.5f} (seg {:.5f}, de {:.5f}, w_de {:.4f})'.format(
                    iter_num, loss.item(), loss_seg.item(), loss_de.item(), w_de))

        if (epoch + 1) % args.val_interval == 0 or epoch == args.epoch - 1:
            val_metrics = val_mode_seg(valloader, _SegOnly(model), os.path.join(snapshot_path, 'val'), epoch + 1)
            val_dice = float(np.mean(val_metrics[1]))
            logging.info('epoch {} source-val dice: {:.5f} (w_de {:.4f})'.format(epoch + 1, val_dice, w_de))
            if val_dice > best_val_dice:
                best_val_dice = val_dice
                torch.save(model.state_dict(), os.path.join(snapshot_path, 'deynet_best.pth'))
                logging.info('saved deynet_best.pth (dice {:.5f})'.format(val_dice))

    save_path = os.path.join(snapshot_path, 'deynet_last_{}.pth'.format(args.epoch))
    torch.save(model.state_dict(), save_path)
    logging.info('saved {}'.format(save_path))
    logging.info('DeY-UNet training finished. best source-val dice {:.5f}'.format(best_val_dice))


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_name', type=str, default='')
    parser.add_argument('--data', type=str, default='isic')
    parser.add_argument('--stage1_pth', type=str, required=True, help='phase-1 ResNet50-UNet checkpoint to bootstrap from')
    parser.add_argument('--random_resize', action='store_true')
    # data roots (mirror train_transunet.py / train_prep_unet.py defaults)
    parser.add_argument('--isic_root', type=str, default=data_path('GSTransUNet/ISIC2017'))
    parser.add_argument('--tn3k_root', type=str, default=data_path('GSTransUNet/Ultrasound/TN3K/tn3k'))
    parser.add_argument('--crag_root', type=str, default=data_path('Pathology/CRAG'))
    parser.add_argument('--glas_root', type=str, default=data_path('Pathology/GlaS/Warwick_QU_Dataset'))
    parser.add_argument('--shenzhen_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Shenzhen'))
    parser.add_argument('--lits_root', type=str, default=data_path('GSTransUNet/LITS'))
    parser.add_argument('--ircad_root', type=str, default=data_path('GSTransUNet/3D-IRCADB'))
    parser.add_argument('--lits_val_mod', type=int, default=10)
    parser.add_argument('--lits_empty_frac', type=float, default=0.2)
    parser.add_argument('--lits_mask', type=str, default='liver')
    parser.add_argument('--montgomery_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Montgomery'))
    parser.add_argument('--sz_val_mod', type=int, default=10)
    parser.add_argument('--w', type=int, default=224)
    parser.add_argument('--h', type=int, default=224)
    # DeY-Net training knobs (paper: Adam 1e-4, mask ratio 0.1)
    parser.add_argument('--base_lr', type=float, default=1e-4)
    parser.add_argument('--lambda_de', type=float, default=1.0, help='max denoising-loss weight w(t)')
    parser.add_argument('--de_ramp_epochs', type=int, default=20, help='epochs over which w(t) ramps up')
    parser.add_argument('--mask_ratio', type=float, default=0.1)
    parser.add_argument('--mask_window', type=int, default=5)
    parser.add_argument('--output_class', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epoch', type=int, default=40)
    parser.add_argument('--deterministic', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--print_interval', type=int, default=20)
    parser.add_argument('--val_interval', type=int, default=5)
    return parser.parse_args()


if __name__ == '__main__':
    train(get_args())
