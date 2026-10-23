"""Source-side training of the PTEA shape-energy model on the phase-1 ResNet50-UNet.

PTEA (Zhang et al., ICCV 2025). Faithful port: negatives via FGSM (Dice-only loss,
matching perturbation.py) on the frozen phase-1 seg model (half the batch) + the
repo's FULL spatial augmentation (class-index masks: shared flip + affine rotate/scale,
plus coarse-dropout + salt-and-pepper on the negatives to diversify OOD shapes,
matching augmentation.py SpatialAugmentation, torch-native since monai is absent).
Per-patch labels via summed abs-diff threshold (utils.create_labels); patch-wise BCE.
-> history/UNET/<tag>_<src>/energy_last.pth. Consumed by --adapter pttea_phase1.
"""
import argparse
import logging
import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.loss import CrossEntropyLoss

from utils.runtime import random_resize
from train_transunet import set_seed, ROOT_DIR, MODEL_DIR, DiceLoss
from train_prep_unet import supervised_loaders, load_unet_stage1
from utils.paths import data_path, vit_npz_path

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)
from networks.unet import ResNet50UNet
from networks.energy_model import ShapeEnergyModel


def create_labels(mask_gt, mask_perturb, n_blocks, threshold):
    """Per-patch label: 1 (in-dist) if summed abs-diff <= threshold, else 0 (OOD)."""
    B, C, H, W = mask_gt.shape
    kh, kw = H // n_blocks, W // n_blocks
    unfold = nn.Unfold(kernel_size=(kh, kw), stride=(kh, kw))
    diff = (unfold(mask_gt) - unfold(mask_perturb)).abs().sum(dim=1)
    return torch.where(diff > threshold, 0.0, 1.0).view(B, 1, n_blocks, n_blocks)


def fgsm_perturb_prob(images, labels, seg_model, delta, dice):
    """FGSM (Dice-only, as repo perturbation.py) -> corrupted softmax prediction."""
    x = images.detach().clone().requires_grad_(True)
    loss = dice(seg_model(x), labels, softmax=True)
    grad = torch.autograd.grad(loss, x)[0]
    x_adv = (x + delta * grad.sign()).detach()
    with torch.no_grad():
        return torch.softmax(seg_model(x_adv), dim=1)


# ---------------- full spatial augmentation (torch-native, on class-index masks) ---------------
def _affine_idx(m, angle_deg, scale, tx, ty):
    """Per-sample affine (rotate/scale/translate) on class-index masks m:(B,H,W) long, nearest."""
    B, H, W = m.shape
    dev = m.device
    a = angle_deg * math.pi / 180.0
    cos, sin = torch.cos(a), torch.sin(a)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = cos * scale; theta[:, 0, 1] = -sin * scale; theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin * scale; theta[:, 1, 1] = cos * scale; theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, (B, 1, H, W), align_corners=False)
    out = F.grid_sample(m.unsqueeze(1).float(), grid, mode='nearest', padding_mode='zeros', align_corners=False)
    return out.squeeze(1).round().long()


def _coarse_dropout(m, n_holes=60, hole=16, p=0.5):
    """Zero-out (background) random square holes on class-index masks m:(B,H,W)."""
    B, H, W = m.shape
    out = m.clone()
    for b in range(B):
        if torch.rand(1).item() >= p:
            continue
        for _ in range(n_holes):
            y = random.randint(0, max(0, H - hole)); x = random.randint(0, max(0, W - hole))
            out[b, y:y + hole, x:x + hole] = 0
    return out


def _salt_pepper_idx(m, num_classes, noise_p=0.05):
    """Salt-and-pepper on class-index masks (flip a fraction of pixels to random class/bg)."""
    r = torch.rand_like(m.float())
    out = m.clone()
    out[r < noise_p / 2] = 0
    if num_classes > 1:
        out[(r >= noise_p / 2) & (r < noise_p)] = torch.randint(1, num_classes, (1,), device=m.device)
    return out


def full_spatial_aug(onehot, perturb, num_classes, p=0.5, noise_p=0.05):
    """Repo-style: onehot_to_mask -> shared flip+affine (both) + extra distortion on the
    negative (perturb) -> convert_to_onehot. Hardens the soft adv (argmax) as the repo does."""
    B = onehot.shape[0]; dev = onehot.device
    m1 = onehot.argmax(1); m2 = perturb.argmax(1)                     # (B,H,W) class idx
    # shared mild geometric transform (keeps m1,m2 aligned so labels reflect the perturbation)
    do = (torch.rand(B, device=dev) < p).float()
    angle = (torch.rand(B, device=dev) * 20 - 10) * do
    scale = 1.0 + (torch.rand(B, device=dev) * 0.2 - 0.1) * do
    m1 = _affine_idx(m1, angle, scale, torch.zeros(B, device=dev), torch.zeros(B, device=dev))
    m2 = _affine_idx(m2, angle, scale, torch.zeros(B, device=dev), torch.zeros(B, device=dev))
    fl = (torch.rand(B, device=dev) < 0.5).view(B, 1, 1)
    m1 = torch.where(fl, torch.flip(m1, [2]), m1)
    m2 = torch.where(fl, torch.flip(m2, [2]), m2)
    # extra OOD distortion on the negative: translate affine + coarse dropout + salt&pepper
    do2 = (torch.rand(B, device=dev) < p).float()
    m2 = _affine_idx(m2, (torch.rand(B, device=dev) * 20 - 10) * do2, torch.ones(B, device=dev),
                     (torch.rand(B, device=dev) * 0.4 - 0.2) * do2, (torch.rand(B, device=dev) * 0.4 - 0.2) * do2)
    m2 = _coarse_dropout(m2, p=p)
    m2 = _salt_pepper_idx(m2, num_classes, noise_p)
    oh = lambda m: F.one_hot(m.clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).float()
    return oh(m1), oh(m2)


def train(args):
    set_seed(args.seed, deterministic=bool(args.deterministic))
    snapshot_path = os.path.join(ROOT_DIR, 'history', 'UNET', '{}_{}'.format(args.tag, args.data))
    os.makedirs(snapshot_path, exist_ok=True)
    logging.basicConfig(filename=os.path.join(snapshot_path, 'log.txt'), level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('PTEA energy training on {} (Dice-only FGSM + full spatial aug, frozen seg {})'.format(
        args.data, args.stage1_pth))

    trainloader, valloader = supervised_loaders(args)
    logging.info('train batches: {}'.format(len(trainloader)))

    if getattr(args, 'arch', 'unet') == 'transunet':
        from train_transunet import build_model
        seg = build_model(args)                                 # VisionTransformer (no npz: load_imagenet_pretrain=False)
        _ck = torch.load(args.stage1_pth, map_location='cpu')
        if isinstance(_ck, dict) and 'state_dict' in _ck:
            _ck = _ck['state_dict']
        _tgt = seg.state_dict()
        _keep = {k: v for k, v in _ck.items() if k in _tgt and tuple(_tgt[k].shape) == tuple(v.shape)}
        seg.load_state_dict(_keep, strict=False)
        logging.info('TU energy: warm-start seg from {} ({} tensors)'.format(args.stage1_pth, len(_keep)))
    else:
        seg = ResNet50UNet(n_classes=args.output_class, pretrained=False).cuda()
        load_unet_stage1(seg, args.stage1_pth)
    seg.eval()
    for p in seg.parameters():
        p.requires_grad_(False)

    energy = ShapeEnergyModel(inshape=(args.h, args.w), num_classes=args.output_class,
                              patch_size=args.patch_size).cuda()
    optimizer = torch.optim.Adam(energy.parameters(), lr=args.lr)
    dice = DiceLoss(args.output_class)
    bce = nn.BCEWithLogitsLoss()
    delta_list = [0.01, 0.03, 0.05, 0.1]

    iter_num = 0
    for epoch in range(args.epoch):
        energy.train()
        losses = []
        for batch in trainloader:
            images, labels = batch[0].cuda().float(), batch[1].cuda().long()
            images, labels = random_resize(args, images, labels)
            labels = labels.long()
            B = images.shape[0]
            onehot = F.one_hot(labels.squeeze(1).clamp(0, args.output_class - 1), args.output_class).permute(0, 3, 1, 2).float()

            perturb = onehot.clone()
            delta = random.choice(delta_list)
            idx = random.sample(range(B), B // 2) if B > 1 else [0]
            with torch.enable_grad():
                perturb[idx] = fgsm_perturb_prob(images[idx], labels[idx], seg, delta, dice)

            onehot_a, perturb_a = full_spatial_aug(onehot, perturb, args.output_class, p=args.aug_p, noise_p=args.noise_p)
            lbl = create_labels(onehot_a, perturb_a, n_blocks=args.patch_size, threshold=args.threshold)
            loss = bce(energy(perturb_a), lbl)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(loss.item()); iter_num += 1
            if iter_num % args.print_interval == 0:
                logging.info('iter {} : bce {:.5f}'.format(iter_num, loss.item()))
        logging.info('epoch {} mean bce {:.5f}'.format(epoch + 1, float(np.mean(losses))))

    save_path = os.path.join(snapshot_path, 'energy_last.pth')
    torch.save(energy.state_dict(), save_path)
    logging.info('saved {}'.format(save_path))


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, default='isic')
    p.add_argument('--stage1_pth', type=str, required=True)
    p.add_argument('--tag', type=str, default='energy', help='output dir prefix: history/UNET/<tag>_<data>')
    p.add_argument('--arch', type=str, default='unet', choices=['unet', 'transunet'])
    p.add_argument('--vit_name', type=str, default='R50-ViT-B_16')
    p.add_argument('--vit_patches_size', type=int, default=16)
    p.add_argument('--n_skip', type=int, default=3)
    p.add_argument('--pretrained_npz', type=str, default=vit_npz_path())
    p.add_argument('--load_imagenet_pretrain', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--random_resize', action='store_true')
    p.add_argument('--isic_root', type=str, default=data_path('GSTransUNet/ISIC2017'))
    p.add_argument('--tn3k_root', type=str, default=data_path('GSTransUNet/Ultrasound/TN3K/tn3k'))
    p.add_argument('--crag_root', type=str, default=data_path('Pathology/CRAG'))
    p.add_argument('--glas_root', type=str, default=data_path('Pathology/GlaS/Warwick_QU_Dataset'))
    p.add_argument('--shenzhen_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Shenzhen'))
    p.add_argument('--lits_root', type=str, default=data_path('GSTransUNet/LITS'))
    p.add_argument('--ircad_root', type=str, default=data_path('GSTransUNet/3D-IRCADB'))
    p.add_argument('--lits_val_mod', type=int, default=10)
    p.add_argument('--lits_empty_frac', type=float, default=0.2)
    p.add_argument('--lits_mask', type=str, default='liver')
    p.add_argument('--montgomery_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Montgomery'))
    p.add_argument('--sz_val_mod', type=int, default=10)
    p.add_argument('--w', type=int, default=224); p.add_argument('--h', type=int, default=224)
    p.add_argument('--patch_size', type=int, default=14)
    p.add_argument('--threshold', type=float, default=50.0)
    p.add_argument('--aug_p', type=float, default=0.5); p.add_argument('--noise_p', type=float, default=0.05)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--output_class', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--epoch', type=int, default=100)
    p.add_argument('--deterministic', type=int, default=1); p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--num_workers', type=int, default=8); p.add_argument('--print_interval', type=int, default=50)
    return p.parse_args()


if __name__ == '__main__':
    train(get_args())
