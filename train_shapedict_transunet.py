"""Prepare a TransUNet with a source-trained shape dictionary and coefficient head for TASD."""
import argparse
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.modules.loss import CrossEntropyLoss
from torch.amp import autocast, GradScaler

from sklearn.decomposition import sparse_encode

from utils.prep_losses import segmentation_loss
from model.backbone import build_model
from utils.source_checkpoint import load_source
from model.utils import DiceLoss
from utils.runtime import random_resize, set_seed, setup_logger
from dataset import supervised_loaders
from train_shapedict_unet import _labels_2d, _masks_flat, collect_source_masks, learn_dictionary
from utils.paths import add_data_paths, vit_npz_path

from model.networks.shapedict_transunet import ShapeDictTransUNet


def train(args):
    set_seed(args.seed, deterministic=bool(args.deterministic))
    snapshot_path = args.output_dir
    setup_logger(snapshot_path)
    logging.info(str(args))

    trainloader, valloader = supervised_loaders(args)
    logging.info('train batches: {}'.format(len(trainloader)))

    # ---- (1) shape dictionary ----
    lam = 1.2 / (args.dict_res)
    dict_path = os.path.join(snapshot_path, 'dictionary.npy')
    logging.info('collecting source masks @res {} (<= {}) ...'.format(args.dict_res, args.max_masks))
    X = collect_source_masks(trainloader, args.dict_res, args.max_masks)
    logging.info('dictionary learning: K={} lambda={:.5f} on {} masks ...'.format(args.K, lam, X.shape[0]))
    D_np = learn_dictionary(X, args.K, lam, args.seed, args.dl_iter)
    np.save(dict_path, D_np)
    logging.info('saved dictionary {} {}'.format(dict_path, D_np.shape))

    # ---- (2) network warm-started from the phase-1 TransUNet ----
    base = build_model(args)                                   # VisionTransformer on cuda (no npz load)
    if args.stage1_pth:
        load_source(base, args.stage1_pth)
    model = ShapeDictTransUNet(base, torch.from_numpy(D_np), n_classes=args.output_class).cuda()

    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(args.output_class)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.base_lr, betas=(0.9, 0.99))
    scaler = GradScaler('cuda', enabled=bool(args.amp))

    iter_num = 0
    for epoch in range(args.epoch):
        model.train()
        for batch in trainloader:
            images = batch[0].cuda(non_blocking=True).float()
            labels = _labels_2d(batch[1]).cuda(non_blocking=True)
            images, labels = random_resize(args, images, labels)
            labels = _labels_2d(labels)

            with autocast('cuda', enabled=bool(args.amp)):
                seg, coef = model(images, return_coef=True)
                l_seg, l_ce, l_dice = segmentation_loss(seg, labels, ce_loss, dice_loss)
            with torch.no_grad():
                y = _masks_flat(labels, args.dict_res).cpu().numpy().astype(np.float64)
                alpha = sparse_encode(y, D_np.astype(np.float64), algorithm='lasso_lars', alpha=lam)
                alpha = torch.from_numpy(alpha).float().cuda()
            l_reg = (1.0 - F.cosine_similarity(coef.float(), alpha, dim=1, eps=1e-8)).mean()
            loss = l_seg + args.beta * l_reg

            if torch.isnan(loss):
                logging.info('iter {}: NaN loss, skipping'.format(iter_num))
                optimizer.zero_grad(); continue
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            if args.grad_clip and args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            iter_num += 1
            if iter_num % args.print_interval == 0:
                logging.info('it {} | total {:.4f} seg {:.4f}(ce {:.3f} dc {:.3f}) regress {:.4f}'.format(
                    iter_num, loss.item(), l_seg.item(), float(l_ce), float(l_dice), l_reg.item()))

    save_path = os.path.join(snapshot_path, 'shapedict_last_{}.pth'.format(args.epoch))
    torch.save(model.state_dict(), save_path)
    logging.info('saved {}'.format(save_path))
    logging.info('Done.')


def get_args():
    p = argparse.ArgumentParser()
    add_data_paths(p)
    p.add_argument('--output_dir', required=True, help='New output directory; must not already exist')
    p.add_argument('--data', type=str, required=True, choices=['isic', 'tn3k', 'shenzhen', 'crag', 'mmwhs_mr', 'mmwhs_ctsrc', 'lits'])
    p.add_argument('--stage1_pth', required=True, help='Source segmentation checkpoint')
    p.add_argument('--random_resize', action='store_true')
    p.add_argument('--lits_val_mod', type=int, default=10)
    p.add_argument('--lits_empty_frac', type=float, default=0.2)
    p.add_argument('--lits_mask', type=str, default='liver')
    p.add_argument('--sz_val_mod', type=int, default=10)
    p.add_argument('--w', type=int, default=224)
    p.add_argument('--h', type=int, default=224)
    p.add_argument('--output_class', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--num_workers', type=int, default=8)
    # TransUNet build args (for build_model)
    p.add_argument('--vit_name', type=str, default='R50-ViT-B_16')
    p.add_argument('--vit_patches_size', type=int, default=16)
    p.add_argument('--n_skip', type=int, default=3)
    p.add_argument('--pretrained_npz', type=str, default=vit_npz_path())
    p.add_argument('--load_imagenet_pretrain', action=argparse.BooleanOptionalAction, default=False)
    # dictionary
    p.add_argument('--K', type=int, default=48)
    p.add_argument('--dict_res', type=int, default=96)
    p.add_argument('--max_masks', type=int, default=1500)
    p.add_argument('--dl_iter', type=int, default=200)
    # network
    p.add_argument('--base_lr', type=float, default=1e-4)
    p.add_argument('--beta', type=float, default=5.0)
    p.add_argument('--epoch', type=int, default=50)
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--grad_clip', type=float, default=10.0)
    p.add_argument('--deterministic', type=int, default=1)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--print_interval', type=int, default=20)
    return p.parse_args()


if __name__ == '__main__':
    train(get_args())
