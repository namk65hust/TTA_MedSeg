"""Learn the TASD dictionary from source masks and prepare the ResNet50-UNet coefficient head."""
import argparse
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.modules.loss import CrossEntropyLoss

from sklearn.decomposition import MiniBatchDictionaryLearning, sparse_encode

from utils.prep_losses import segmentation_loss
from utils.source_checkpoint import load_source
from model.utils import DiceLoss
from utils.runtime import random_resize, set_seed, setup_logger
from dataset import supervised_loaders
from utils.paths import add_data_paths

from model.networks.unet import ResNet50UNet
from model.networks.shapedict_unet import ShapeDictUNet


def _labels_2d(labels):
    if labels.dim() == 4:
        labels = labels.squeeze(1)
    return labels.long()


def _masks_flat(labels, res):
    """(B,H,W) class-index labels -> (B, res*res) binary foreground vectors (nearest resize)."""
    y = (labels > 0).float().unsqueeze(1)
    y = F.interpolate(y, size=(res, res), mode='nearest')
    return y.view(y.size(0), -1)


def collect_source_masks(trainloader, res, max_masks):
    chunks, total = [], 0
    for batch in trainloader:
        labels = _labels_2d(batch[1])
        chunks.append(_masks_flat(labels, res).cpu().numpy())
        total += chunks[-1].shape[0]
        if total >= max_masks:
            break
    X = np.concatenate(chunks, 0)[:max_masks].astype(np.float64)
    return X


def learn_dictionary(X, K, lam, seed, max_iter):
    dl = MiniBatchDictionaryLearning(
        n_components=K, alpha=lam, batch_size=128, max_iter=max_iter,
        transform_algorithm='lasso_lars', transform_alpha=lam, random_state=seed)
    dl.fit(X)
    return dl.components_.astype(np.float32)                    # (K, res*res)


def train(args):
    set_seed(args.seed, deterministic=bool(args.deterministic))
    snapshot_path = args.output_dir
    setup_logger(snapshot_path)
    logging.info(str(args))

    trainloader, valloader = supervised_loaders(args)
    logging.info('train batches: {}'.format(len(trainloader)))

    # ---- (1) shape dictionary ----
    lam = 1.2 / (args.dict_res)                                 # 1.2/sqrt(m), m = dict_res^2
    dict_path = os.path.join(snapshot_path, 'dictionary.npy')
    logging.info('collecting source masks @res {} (<= {}) ...'.format(args.dict_res, args.max_masks))
    X = collect_source_masks(trainloader, args.dict_res, args.max_masks)
    logging.info('dictionary learning: K={} lambda={:.5f} on {} masks ...'.format(args.K, lam, X.shape[0]))
    D_np = learn_dictionary(X, args.K, lam, args.seed, args.dl_iter)
    np.save(dict_path, D_np)
    logging.info('saved dictionary {} {}'.format(dict_path, D_np.shape))

    # ---- (2) network with the shape dictionary ----
    base = ResNet50UNet(n_classes=args.output_class, pretrained=(not args.stage1_pth)).cuda()
    if args.stage1_pth:
        load_source(base, args.stage1_pth)
    model = ShapeDictUNet(base, torch.from_numpy(D_np), n_classes=args.output_class).cuda()

    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(args.output_class)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.base_lr, betas=(0.9, 0.99))

    iter_num = 0
    for epoch in range(args.epoch):
        model.train()
        for batch in trainloader:
            images = batch[0].cuda(non_blocking=True).float()
            labels = _labels_2d(batch[1]).cuda(non_blocking=True)
            images, labels = random_resize(args, images, labels)
            labels = _labels_2d(labels)

            seg, coef = model(images, return_coef=True)
            l_seg, l_ce, l_dice = segmentation_loss(seg, labels, ce_loss, dice_loss)
            with torch.no_grad():                              # GT sparse codes under the frozen dictionary
                y = _masks_flat(labels, args.dict_res).cpu().numpy().astype(np.float64)
                alpha = sparse_encode(y, D_np.astype(np.float64), algorithm='lasso_lars', alpha=lam)
                alpha = torch.from_numpy(alpha).float().cuda()
            l_reg = (1.0 - F.cosine_similarity(coef, alpha, dim=1, eps=1e-8)).mean()
            loss = l_seg + args.beta * l_reg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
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
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--num_workers', type=int, default=8)
    # dictionary
    p.add_argument('--K', type=int, default=48, help='number of shape templates (paper: 48)')
    p.add_argument('--dict_res', type=int, default=96, help='resolution the dictionary is learned at (mask side length)')
    p.add_argument('--max_masks', type=int, default=1500, help='cap on #masks used for dictionary learning')
    p.add_argument('--dl_iter', type=int, default=200, help='MiniBatchDictionaryLearning max_iter')
    # network
    p.add_argument('--base_lr', type=float, default=1e-3)
    p.add_argument('--beta', type=float, default=5.0, help='weight on the coefficient-regression loss (paper: 5)')
    p.add_argument('--epoch', type=int, default=50)
    p.add_argument('--deterministic', type=int, default=1)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--print_interval', type=int, default=20)
    return p.parse_args()


if __name__ == '__main__':
    train(get_args())
