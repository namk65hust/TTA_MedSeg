"""Preparation-phase training for the ResNet50-UNet (PrepUNet).

The UNet counterpart of train_prep.py. Warm-starts from a UNet Phase-1 checkpoint
(history/UNET/<src>/last_epoch_80.pth) and jointly trains:
    L = L_seg(0.5CE+0.5Dice)
        + consistency_weight * L_dual-consistency(SDF<->seg)   (ramped)
        + args.consis_weight  * L_SDF
        + args.lambda_global  * L_global   (heteroscedastic descriptors)
        + args.lambda_trans   * L_transform (appearance-invariance / geo-equivariance)
AMP + gradient clipping + per-term logging + source val. After training it runs a
no-adaptation cross-domain evaluation on the matched target and logs target Dice,
so it is directly comparable to the UNet phase-1 no-adapt numbers. Saves to
history/UNET_PREP/<data>/. No target labels used in training.

Source->target map: isic->ph2, tn3k->ddti, shenzhen->montgomery, crag->glas.
"""
import argparse
import copy
import logging
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from torch.nn.modules.loss import CrossEntropyLoss
from torch.cuda.amp import autocast, GradScaler

from dataset import get_data
from utils.runtime import random_resize
from utils.validate import val_mode_seg, val_mode_seg_multi_scale_transunet
from utils.global_descriptors import compute_gt_descriptors, resolve_active
from utils.transform_consistency import TransformConsistency
from utils.prep_losses import (
    segmentation_loss, sdf_regression_loss, sdf_seg_consistency,
    global_descriptor_loss, aggregate_total_loss,
)
from utils.learning_rate import get_current_consistency_weight
from train_transunet import set_seed, ROOT_DIR, MODEL_DIR, DiceLoss
from utils.paths import data_path

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)
from networks.unet import ResNet50UNet
from networks.prep_unet import PrepUNet, SegOnly

SRC2TGT = {'isic': 'ph2', 'tn3k': 'ddti', 'shenzhen': 'montgomery', 'crag': 'glas'}


def infer_is_rgb(data):
    d = data.lower()
    return ('isic' in d) or ('ph' in d) or ('crag' in d) or ('glas' in d)


def supervised_loaders(args):
    if 'isic' in args.data.lower():
        import dataset as ds
        train_ds = ConcatDataset([
            ds.MyDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h), split='train'),
            ds.MyDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h), split='test'),
        ])
        val_ds = ds.MyValDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h))
        return (DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                           num_workers=args.num_workers, pin_memory=True),
                DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True))
    loaders = get_data(args)
    return loaders['trainloader'], loaders['valloader']


def load_unet_stage1(base, path):
    ckpt = torch.load(path, map_location='cpu')
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        ckpt = ckpt['model']
    missing, unexpected = base.load_state_dict(ckpt, strict=False)
    logging.info('UNet stage-1 warm-start: {} (missing {}, unexpected {})'.format(path, len(missing), len(unexpected)))


def evaluate_target(args, model, snapshot_path):
    tgt = args.target_data or SRC2TGT.get(args.data)
    if not tgt:
        logging.info('No target mapping for {}; skip cross-domain eval.'.format(args.data))
        return
    tgt_args = copy.copy(args)
    tgt_args.data = tgt
    if 'ph' in tgt.lower():
        tgt_args.ph2_test = True
    logging.info('=== Cross-domain NO-ADAPT eval on target: {} ==='.format(tgt))
    testloader = get_data(tgt_args)['testloader']
    logging.info('Target test samples: {}'.format(len(testloader.dataset)))
    m = val_mode_seg_multi_scale_transunet(
        tgt_args, testloader, SegOnly(model), os.path.join(snapshot_path, 'target_{}'.format(tgt)), visualize=False)
    logging.info('PREP-UNET TARGET {} -> Dice {:.4f} | JAC {:.4f} | ACC {:.4f} | SEN {:.4f} | SPE {:.4f}'.format(
        tgt, float(np.mean(m[1])), float(np.mean(m[4])), float(np.mean(m[0])), float(np.mean(m[2])), float(np.mean(m[3]))))


def train(args):
    set_seed(args.seed, deterministic=bool(args.deterministic))
    snapshot_path = os.path.join(ROOT_DIR, 'history', 'UNET_PREP', args.data)
    os.makedirs(snapshot_path, exist_ok=True)
    logging.basicConfig(filename=os.path.join(snapshot_path, 'log.txt'), level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    active = resolve_active(args.descriptors if args.descriptors != 'all' else None)
    is_rgb = args.rgb if args.rgb is not None else infer_is_rgb(args.data)
    logging.info('PrepUNet on {} | descriptors={} | rgb={} | warm-start={}'.format(
        args.data, active, is_rgb, args.stage1_pth))

    trainloader, valloader = supervised_loaders(args)
    logging.info('train batches: {}, val samples: {}'.format(len(trainloader), len(valloader.dataset)))

    base = ResNet50UNet(n_classes=args.output_class, pretrained=(not args.stage1_pth)).cuda()
    if args.stage1_pth:
        load_unet_stage1(base, args.stage1_pth)
    model = PrepUNet(base, n_classes=args.output_class, active_descriptors=active,
                     gdm_trunk_dim=args.gdm_dim, gdm_dropout=args.gdm_dropout).cuda()

    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(args.output_class)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.base_lr,
                                momentum=args.momentum, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=bool(args.amp))
    tc = TransformConsistency(n_classes=args.output_class, active=active, is_rgb=is_rgb,
                              appearance_strength=args.appearance_strength, appearance_p=args.appearance_p)

    iter_num = 0
    max_iterations = args.epoch * len(trainloader)
    best_val = 0.0
    for epoch in range(args.epoch):
        model.train()
        cw = get_current_consistency_weight(epoch)
        for batch in trainloader:
            images, labels, _ = batch
            images = images.cuda(non_blocking=True).float()
            labels = labels.cuda(non_blocking=True).long()
            images, labels = random_resize(args, images, labels)
            labels = labels.long()

            with autocast(enabled=bool(args.amp)):
                out = model(images, mode='all')
                seg, sdf, desc = out['seg'], out['sdf'], out['descriptors']
                l_seg, l_ce, l_dice = segmentation_loss(seg, labels, ce_loss, dice_loss)
                l_sdf = sdf_regression_loss(sdf, labels)
                l_cons = sdf_seg_consistency(sdf, seg)
                gt_desc, valid = compute_gt_descriptors(labels, args.output_class, active)
                l_global, glogs = global_descriptor_loss(desc, gt_desc, valid, active)
                l_trans, tlogs = tc(model, images, labels)
                parts = {'seg': l_seg, 'consistency': l_cons, 'sdf': l_sdf,
                         'global': l_global, 'transform': l_trans}
                loss = aggregate_total_loss(parts, cw, args.consis_weight, args.lambda_global, args.lambda_trans)

            if torch.isnan(loss):
                logging.info('iter {}: NaN loss, skipping'.format(iter_num))
                optimizer.zero_grad()
                continue
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            if args.grad_clip and args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            lr = args.base_lr * (1.0 - iter_num / max(max_iterations, 1)) ** args.power
            for pg in optimizer.param_groups:
                pg['lr'] = lr
            iter_num += 1
            if iter_num % args.print_interval == 0:
                mae = ' '.join('{}:{:.3f}'.format(n, float(glogs.get(n + '_mae', 0.0))) for n in active)
                logging.info('it {} | total {:.4f} seg {:.4f}(ce {:.3f} dc {:.3f}) sdf {:.4f} cons {:.4f} '
                             'glob {:.4f} trans {:.4f}[{}] cw {:.3f} | MAE[{}]'.format(
                                 iter_num, loss.item(), l_seg.item(), float(l_ce), float(l_dice),
                                 l_sdf.item(), l_cons.item(), l_global.item(), float(l_trans),
                                 tlogs.get('geo', '-'), cw, mae))

        if (epoch + 1) % args.val_interval == 0 or epoch == args.epoch - 1:
            vm = val_mode_seg(valloader, SegOnly(model), os.path.join(snapshot_path, 'val'), epoch + 1)
            val_dice = float(np.mean(vm[1]))
            logging.info('epoch {} source-val dice: {:.4f}'.format(epoch + 1, val_dice))
            if val_dice > best_val:
                best_val = val_dice
                torch.save(model.state_dict(), os.path.join(snapshot_path, 'prep_best.pth'))
                logging.info('saved prep_best.pth (dice {:.4f})'.format(val_dice))
        if (epoch + 1) % args.save_interval == 0 or epoch == args.epoch - 1:
            torch.save(model.state_dict(), os.path.join(snapshot_path, 'prep_last_{}.pth'.format(epoch + 1)))

    logging.info('PrepUNet training on {} finished. best source-val dice {:.4f}'.format(args.data, best_val))
    evaluate_target(args, model, snapshot_path)
    logging.info('Done.')


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, required=True, choices=['isic', 'tn3k', 'shenzhen', 'crag', 'mmwhs_mr', 'mmwhs_ct', 'mmwhs_ctsrc', 'lits'])
    p.add_argument('--mmwhs_root', type=str, default=data_path('MMWHS/npy'))
    p.add_argument('--target_data', type=str, default='')
    p.add_argument('--stage1_pth', type=str, default='', help='UNet phase-1 ckpt to warm-start (history/UNET/<src>/last_epoch_80.pth)')
    p.add_argument('--random_resize', action='store_true')
    p.add_argument('--isic_root', type=str, default=data_path('GSTransUNet/ISIC2017'))
    p.add_argument('--ph2_root', type=str, default=data_path('GSTransUNet/PH2/PH2Dataset'))
    p.add_argument('--ddti_root', type=str, default=data_path('GSTransUNet/Ultrasound/DDTI/2_preprocessed_data/stage1'))
    p.add_argument('--tn3k_root', type=str, default=data_path('GSTransUNet/Ultrasound/TN3K/tn3k'))
    p.add_argument('--crag_root', type=str, default=data_path('Pathology/CRAG'))
    p.add_argument('--glas_root', type=str, default=data_path('Pathology/GlaS/Warwick_QU_Dataset'))
    p.add_argument('--glas_split', type=str, default='all')
    p.add_argument('--shenzhen_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Shenzhen'))
    p.add_argument('--lits_root', type=str, default=data_path('GSTransUNet/LITS'))
    p.add_argument('--ircad_root', type=str, default=data_path('GSTransUNet/3D-IRCADB'))
    p.add_argument('--lits_val_mod', type=int, default=10)
    p.add_argument('--lits_empty_frac', type=float, default=0.2)
    p.add_argument('--lits_mask', type=str, default='liver')
    p.add_argument('--montgomery_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Montgomery'))
    p.add_argument('--sz_val_mod', type=int, default=10)
    p.add_argument('--ph2_test', action='store_true')
    p.add_argument('--fold', type=int, default=None)
    p.add_argument('--w', type=int, default=224)
    p.add_argument('--h', type=int, default=224)
    p.add_argument('--base_lr', type=float, default=0.01)
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--power', type=float, default=0.9)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--output_class', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--epoch', type=int, default=50)
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--grad_clip', type=float, default=10.0)
    p.add_argument('--consis_weight', type=float, default=5.0)
    p.add_argument('--lambda_global', type=float, default=1.0)
    p.add_argument('--lambda_trans', type=float, default=1.0)
    p.add_argument('--descriptors', type=str, default='all')
    p.add_argument('--appearance_strength', type=float, default=1.0)
    p.add_argument('--appearance_p', type=float, default=0.5)
    p.add_argument('--gdm_dim', type=int, default=256)
    p.add_argument('--gdm_dropout', type=float, default=0.1)
    p.add_argument('--rgb', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--deterministic', type=int, default=1)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--print_interval', type=int, default=20)
    p.add_argument('--val_interval', type=int, default=5)
    p.add_argument('--save_interval', type=int, default=25)
    args = p.parse_args()
    if args.descriptors.strip().lower() == 'all':
        args.descriptors = None
    return args


if __name__ == '__main__':
    train(get_args())
