"""Preparation-phase training pipeline for the original TransUNet.

Trains the original TransUNet (seg head + 0.5*CE+0.5*Dice) jointly with:
  * an SDF head + SDF<->seg consistency (phase-2 style), and
  * a probabilistic Global Descriptor Module supervised by mask-derived global
    shape descriptors (heteroscedastic) + a transform-consistency term enforcing
    appearance-invariance / geometric-equivariance of the descriptor predictions.

    L = L_seg
        + consistency_weight * consistency_loss      (ramped, SDF<->seg)
        + args.consis_weight  * loss_sdf
        + args.lambda_global  * L_global
        + args.lambda_trans   * L_transform

Features: AMP mixed precision, checkpoint save/load (+ resume), per-term logging
(seg CE/Dice, each descriptor loss, predicted uncertainty, descriptor MAE,
transform-consistency, val Dice), and an end-of-run cross-domain seg evaluation
on a target dataset. No target-domain labels are used in training.
"""
import argparse
import copy
import logging
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.nn.modules.loss import CrossEntropyLoss
from torch.cuda.amp import autocast, GradScaler
from tensorboardX import SummaryWriter

from dataset import get_data
from utils.runtime import random_resize
from utils.validate import val_mode_seg, val_mode_seg_multi_scale_transunet
from utils.global_descriptors import compute_gt_descriptors, resolve_active
from utils.transform_consistency import TransformConsistency, DEFAULT_GEOS
from utils.prep_losses import (
    segmentation_loss, sdf_regression_loss, sdf_seg_consistency,
    global_descriptor_loss, aggregate_total_loss,
)
from utils.learning_rate import get_current_consistency_weight
from train_transunet import build_model, set_seed, setup_logger, ROOT_DIR, MODEL_DIR, DiceLoss
from utils.paths import data_path, vit_npz_path

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)
from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
from networks.prep_transunet import PrepTransUNet, SegOnly


def prep_loaders(args):
    """Fully-supervised source loaders for the preparation phase.

    get_data's ISIC branch is semi-supervised: half of every batch is an
    `label=False` stream whose 'mask' is the image thresholded (an all-ones dummy)
    — wrong for supervised training. So for ISIC we build a clean labeled loader
    (train+test, real masks). shenzhen/tn3k are already fully supervised in get_data.
    """
    if 'isic' in args.data.lower():
        import dataset as ds
        train_ds = torch.utils.data.ConcatDataset([
            ds.MyDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h), split='train'),
            ds.MyDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h), split='test'),
        ])
        val_ds = ds.MyValDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h))
        trainloader = torch.utils.data.DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
            num_workers=args.num_workers, pin_memory=True)
        valloader = torch.utils.data.DataLoader(
            val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        return {'trainloader': trainloader, 'valloader': valloader, 'testloader': None}
    return get_data(args)


def build_config(args):
    cfg = CONFIGS_ViT_seg[args.vit_name]
    cfg.n_classes = args.output_class
    cfg.n_skip = args.n_skip
    if args.vit_name.find('R50') != -1:
        cfg.patches.grid = (int(args.w / args.vit_patches_size), int(args.h / args.vit_patches_size))
    return cfg


def infer_is_rgb(data):
    d = data.lower()
    return ('isic' in d) or ('ph' in d) or ('crag' in d) or ('glas' in d)


def save_checkpoint(path, model, optimizer, scaler, epoch, best_val):
    torch.save({'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(),
                'epoch': epoch, 'best_val': best_val}, path)


def load_checkpoint(path, model, optimizer=None, scaler=None, map_location='cpu'):
    ckpt = torch.load(path, map_location=map_location)
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    logging.info('Loaded prep checkpoint {} (missing {}, unexpected {})'.format(
        path, len(missing), len(unexpected)))
    start_epoch, best_val = 0, 0.0
    if isinstance(ckpt, dict):
        if optimizer is not None and 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        if scaler is not None and 'scaler' in ckpt:
            scaler.load_state_dict(ckpt['scaler'])
        start_epoch = int(ckpt.get('epoch', -1)) + 1
        best_val = float(ckpt.get('best_val', 0.0))
    return start_epoch, best_val


def evaluate_target(args, model, snapshot_path):
    """Cross-domain seg evaluation on the target test set (no adaptation)."""
    tgt_args = copy.copy(args)
    tgt_args.data = args.target_data
    if 'ph' in args.target_data.lower():
        tgt_args.ph2_test = True
    logging.info('=== Cross-domain evaluation on target: {} ==='.format(args.target_data))
    testloader = get_data(tgt_args)['testloader']
    logging.info('Target test samples: {}'.format(len(testloader.dataset)))
    metrics = val_mode_seg_multi_scale_transunet(
        tgt_args, testloader, SegOnly(model),
        os.path.join(snapshot_path, 'target_{}'.format(args.target_data)),
        visualize=False)
    acc, dice, sen, spe, jac = metrics[0], metrics[1], metrics[2], metrics[3], metrics[4]
    logging.info('TARGET {} -> Dice {:.4f} | JAC {:.4f} | ACC {:.4f} | SEN {:.4f} | SPE {:.4f}'.format(
        args.target_data, float(np.mean(dice)), float(np.mean(jac)),
        float(np.mean(acc)), float(np.mean(sen)), float(np.mean(spe))))


def train(args):
    set_seed(args.seed, deterministic=bool(args.deterministic))
    snapshot_path = os.path.join(ROOT_DIR, 'history', args.exp_name)
    setup_logger(snapshot_path)
    logging.info(str(args))
    active = resolve_active(args.descriptors)
    is_rgb = args.rgb if args.rgb is not None else infer_is_rgb(args.data)
    logging.info('Preparation training on {} | descriptors={} | rgb={} | amp={}'.format(
        args.data, active, is_rgb, bool(args.amp)))

    loaders = prep_loaders(args)
    trainloader, valloader = loaders['trainloader'], loaders['valloader']
    logging.info('train batches: {}, val samples: {}'.format(len(trainloader), len(valloader.dataset)))

    base = build_model(args)
    if args.stage1_pth:
        from train_deynet import _load_stage1
        _load_stage1(base, args.stage1_pth)
    cfg = build_config(args)
    model = PrepTransUNet(base, cfg, n_classes=args.output_class, active_descriptors=active,
                          gdm_trunk_dim=args.gdm_dim, gdm_dropout=args.gdm_dropout).cuda()

    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(args.output_class)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.base_lr,
                                momentum=args.momentum, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=bool(args.amp))
    tc = TransformConsistency(n_classes=args.output_class, active=active, is_rgb=is_rgb,
                              geos=args.geos.split(',') if args.geos else DEFAULT_GEOS,
                              appearance_strength=args.appearance_strength,
                              appearance_p=args.appearance_p)
    writer = SummaryWriter(os.path.join(snapshot_path, 'tb')) if SummaryWriter is not None else None

    start_epoch, best_val = 0, 0.0
    if args.resume and os.path.exists(args.resume):
        start_epoch, best_val = load_checkpoint(args.resume, model, optimizer, scaler)
        logging.info('resumed from epoch {} (best_val {:.4f})'.format(start_epoch, best_val))

    iter_num = start_epoch * len(trainloader)
    max_iterations = args.epoch * len(trainloader)

    for epoch in range(start_epoch, args.epoch):
        model.train()
        cw = 0.0 if getattr(args, 'no_dual_cons', False) else get_current_consistency_weight(epoch)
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
                loss = aggregate_total_loss(parts, cw, args.consis_weight,
                                            args.lambda_global, args.lambda_trans)

            if torch.isnan(loss):
                logging.info('iter {}: NaN loss, skipping'.format(iter_num))
                optimizer.zero_grad()
                continue

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            # Gradient clipping: the heteroscedastic descriptor heads (esp. softplus
            # moments) can take a divergent step at base_lr 0.01 -> loss explosion -> NaN
            # (observed on shenzhen). Clip the global grad norm to keep training stable.
            if args.grad_clip and args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            lr = args.base_lr * (1.0 - iter_num / max(max_iterations, 1)) ** args.power
            for pg in optimizer.param_groups:
                pg['lr'] = lr
            iter_num += 1

            if writer is not None:
                writer.add_scalar('loss/total', loss.item(), iter_num)
                writer.add_scalar('loss/seg', l_seg.item(), iter_num)
                writer.add_scalar('loss/seg_ce', float(l_ce), iter_num)
                writer.add_scalar('loss/seg_dice', float(l_dice), iter_num)
                writer.add_scalar('loss/sdf', l_sdf.item(), iter_num)
                writer.add_scalar('loss/consistency', l_cons.item(), iter_num)
                writer.add_scalar('loss/global', l_global.item(), iter_num)
                writer.add_scalar('loss/transform', float(l_trans), iter_num)
                writer.add_scalar('info/consistency_weight', cw, iter_num)
                for k, v in glogs.items():
                    writer.add_scalar('global/{}'.format(k), float(v), iter_num)
                for k, v in tlogs.items():
                    if k != 'geo':
                        writer.add_scalar('transform/{}'.format(k), float(v), iter_num)

            if iter_num % args.print_interval == 0:
                mae_str = ' '.join('{}:{:.4f}'.format(n, float(glogs.get(n + '_mae', 0.0))) for n in active)
                unc_str = ' '.join('{}:{:.3f}'.format(n, float(glogs.get(n + '_unc', 0.0))) for n in active)
                logging.info(
                    'it {} | total {:.4f} seg {:.4f}(ce {:.3f} dc {:.3f}) sdf {:.4f} cons {:.4f} '
                    'glob {:.4f} trans {:.4f}[{}] cw {:.3f}\n        MAE[{}]  UNC[{}]'.format(
                        iter_num, loss.item(), l_seg.item(), float(l_ce), float(l_dice),
                        l_sdf.item(), l_cons.item(), l_global.item(), float(l_trans),
                        tlogs.get('geo', '-'), cw, mae_str, unc_str))

        # ---- validation (source) ----
        if (epoch + 1) % args.val_interval == 0 or epoch == args.epoch - 1:
            val_metrics = val_mode_seg(valloader, SegOnly(model),
                                       os.path.join(snapshot_path, 'val'), epoch + 1)
            val_dice = float(np.mean(val_metrics[1]))
            logging.info('epoch {} source-val dice: {:.4f}'.format(epoch + 1, val_dice))
            if writer is not None:
                writer.add_scalar('val/dice', val_dice, epoch + 1)
            if val_dice > best_val:
                best_val = val_dice
                save_checkpoint(os.path.join(snapshot_path, 'prep_best.pth'),
                                model, optimizer, scaler, epoch, best_val)
                logging.info('saved prep_best.pth (dice {:.4f})'.format(val_dice))

        save_checkpoint(os.path.join(snapshot_path, 'prep_ckpt.pth'),
                        model, optimizer, scaler, epoch, best_val)

    final_path = os.path.join(snapshot_path, 'prep_last_{}.pth'.format(args.epoch))
    save_checkpoint(final_path, model, optimizer, scaler, args.epoch - 1, best_val)
    logging.info('saved {} | best source-val dice {:.4f}'.format(final_path, best_val))

    if args.target_data:
        evaluate_target(args, model, snapshot_path)
    if writer is not None:
        writer.close()
    logging.info('Preparation training finished.')


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--exp_name', type=str, required=True)
    p.add_argument('--data', type=str, default='isic')
    p.add_argument('--target_data', type=str, default='', help='target dataset for cross-domain eval after training')
    p.add_argument('--stage1_pth', type=str, default='', help='optional phase-1 checkpoint to warm-start the backbone')
    p.add_argument('--resume', type=str, default='', help='prep checkpoint to resume from')
    p.add_argument('--random_resize', action='store_true')
    # data roots
    p.add_argument('--isic_root', type=str, default=data_path('GSTransUNet/ISIC2017'))
    p.add_argument('--ph2_root', type=str, default=data_path('GSTransUNet/PH2/PH2Dataset'))
    p.add_argument('--ddti_root', type=str, default=data_path('GSTransUNet/Ultrasound/DDTI/2_preprocessed_data/stage1'))
    p.add_argument('--tn3k_root', type=str, default=data_path('GSTransUNet/Ultrasound/TN3K/tn3k'))
    p.add_argument('--crag_root', type=str, default=data_path('Pathology/CRAG'))
    p.add_argument('--glas_root', type=str, default=data_path('Pathology/GlaS/Warwick_QU_Dataset'))
    p.add_argument('--lits_root', type=str, default=data_path('GSTransUNet/LITS'))
    p.add_argument('--ircad_root', type=str, default=data_path('GSTransUNet/3D-IRCADB'))
    p.add_argument('--lits_empty_frac', type=float, default=0.2)
    p.add_argument('--lits_val_mod', type=int, default=10)
    p.add_argument('--lits_mask', choices=['liver', 'tumor'], default='liver')
    p.add_argument('--lits_empty_weight', type=float, default=1.0)
    p.add_argument('--ircad_liver_only', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--shenzhen_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Shenzhen'))
    p.add_argument('--montgomery_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Montgomery'))
    p.add_argument('--sz_val_mod', type=int, default=10)
    p.add_argument('--ph2_test', action='store_true')
    p.add_argument('--fold', type=int, default=None)
    p.add_argument('--w', type=int, default=224)
    p.add_argument('--h', type=int, default=224)
    # optimisation (original TransUNet recipe: SGD + poly)
    p.add_argument('--base_lr', type=float, default=0.01)
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--power', type=float, default=0.9)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--output_class', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--epoch', type=int, default=50)
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--grad_clip', type=float, default=10.0, help='max global grad norm (0 disables)')
    # loss weights
    p.add_argument('--consis_weight', type=float, default=5.0, help='weight on SDF regression loss (phase-2 name)')
    p.add_argument('--lambda_global', type=float, default=1.0)
    p.add_argument('--lambda_trans', type=float, default=1.0)
    p.add_argument('--no_dual_cons', action='store_true',
                   help='prep ablation: disable the ramped SDF<->seg dual-consistency term (cw=0)')
    # descriptor / consistency config
    p.add_argument('--descriptors', type=str, default='all',
                   help="comma list of {fg_ratio,centroid,moments2,boundary_area} or 'all'")
    p.add_argument('--geos', type=str, default='', help='comma list of geometric transforms (default: all)')
    p.add_argument('--appearance_strength', type=float, default=1.0)
    p.add_argument('--appearance_p', type=float, default=0.5)
    p.add_argument('--gdm_dim', type=int, default=256)
    p.add_argument('--gdm_dropout', type=float, default=0.1)
    p.add_argument('--rgb', action=argparse.BooleanOptionalAction, default=None)
    # misc
    p.add_argument('--n_gpu', type=int, default=1)
    p.add_argument('--deterministic', type=int, default=1)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--n_skip', type=int, default=3)
    p.add_argument('--vit_name', type=str, default='R50-ViT-B_16')
    p.add_argument('--vit_patches_size', type=int, default=16)
    p.add_argument('--pretrained_npz', type=str, default=vit_npz_path())
    p.add_argument('--load_imagenet_pretrain', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--print_interval', type=int, default=20)
    p.add_argument('--val_interval', type=int, default=5)
    args = p.parse_args()
    if args.descriptors.strip().lower() == 'all':
        args.descriptors = None  # resolve_active(None) -> all
    return args


if __name__ == '__main__':
    train(get_args())
