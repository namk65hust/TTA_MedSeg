import argparse
import logging
import os
import random
import sys
import importlib.util

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.modules.loss import CrossEntropyLoss
from tensorboardX import SummaryWriter


from dataset import get_data
from utils.runtime import random_resize
from utils.validate import val_mode_seg, val_mode_seg_multi_scale_transunet
from utils.paths import data_path, vit_npz_path

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT_DIR, 'model')
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
from networks.vit_seg_modeling import VisionTransformer as ViT_seg

_utils_spec = importlib.util.spec_from_file_location('transunet_model_utils', os.path.join(MODEL_DIR, 'utils.py'))
_model_utils = importlib.util.module_from_spec(_utils_spec)
_utils_spec.loader.exec_module(_model_utils)
DiceLoss = _model_utils.DiceLoss


def _is_lits(args):
    return 'lits' in getattr(args, 'data', '').lower()


def _weighted_sample_mean(values, weights):
    return torch.sum(values * weights) / torch.clamp(torch.sum(weights), min=1e-6)


def set_seed(seed, deterministic=True):
    if deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
    else:
        cudnn.benchmark = True
        cudnn.deterministic = False

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def setup_logger(snapshot_path):
    os.makedirs(snapshot_path, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(snapshot_path, 'log.txt'),
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
        force=True,
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))


def build_model(args):
    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.output_class
    config_vit.n_skip = args.n_skip
    if args.pretrained_npz:
        config_vit.pretrained_path = args.pretrained_npz
    if args.vit_name.find('R50') != -1:
        config_vit.patches.grid = (int(args.w / args.vit_patches_size), int(args.h / args.vit_patches_size))

    model = ViT_seg(config_vit, img_size=args.w, num_classes=config_vit.n_classes).cuda()
    if args.load_imagenet_pretrain:
        logging.info('Loading pretrained weights from {}'.format(config_vit.pretrained_path))
        model.load_from(weights=np.load(config_vit.pretrained_path))
        logging.info('Load Pre-trained Model Finish!')
    return model



def train(args):
    set_seed(args.seed, deterministic=bool(args.deterministic))
    snapshot_path = os.path.join(ROOT_DIR, 'history', args.exp_name)
    setup_logger(snapshot_path)
    logging.info(str(args))
    logging.info('Stage 1: TransUNet segmentation-only on {}'.format(args.data))
    logging.info('Train loss follows original TransUNet: loss = 0.5 * CE + 0.5 * Dice')
    if _is_lits(args):
        logging.info('LiTS mask target: {}'.format(args.lits_mask))
        logging.info('LiTS empty-slice weight: {}'.format(args.lits_empty_weight))

    loaders = get_data(args)
    trainloader = loaders['trainloader']
    valloader = loaders['valloader']
    testloader = loaders['testloader']
    logging.info(
        'Data size -> train batches: {}, val samples: {}, test samples: {}'.format(
            len(trainloader), len(valloader.dataset), len(testloader.dataset)
        )
    )

    model = build_model(args)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)

    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(args.output_class)
    optimizer = optim.SGD(model.parameters(), lr=args.base_lr, momentum=args.momentum, weight_decay=args.weight_decay)
    writer = SummaryWriter(os.path.join(snapshot_path, 'tb')) if SummaryWriter is not None else None

    iter_num = 0
    max_iterations = args.epoch * len(trainloader)
    best_val_dice = 0.0

    for epoch in range(args.epoch):
        model.train()
        for batch in trainloader:
            images, labels, _ = batch
            images = images.cuda(non_blocking=True).float()
            labels = labels.cuda(non_blocking=True).long()
            images, labels = random_resize(args, images, labels)
            labels = labels.long()

            outputs = model(images)
            if not _is_lits(args):
                loss_ce = ce_loss(outputs, labels)
                loss_dice = dice_loss(outputs, labels, softmax=True)
            else:
                empty = labels.float().sum(dim=(1, 2)) == 0
                sample_weights = torch.ones(labels.shape[0], dtype=torch.float32, device=labels.device)
                sample_weights[empty] = float(args.lits_empty_weight)

                loss_ce_per_sample = F.cross_entropy(outputs, labels, reduction='none').reshape(labels.shape[0], -1).mean(dim=1)
                loss_ce = _weighted_sample_mean(loss_ce_per_sample, sample_weights)

                outputs_softmax = torch.softmax(outputs, dim=1)
                labels_one_hot = torch.cat(
                    [(labels == i).unsqueeze(1) for i in range(args.output_class)],
                    dim=1,
                ).float()
                smooth = 1e-5
                intersect = torch.sum(outputs_softmax * labels_one_hot, dim=(2, 3))
                y_sum = torch.sum(labels_one_hot * labels_one_hot, dim=(2, 3))
                z_sum = torch.sum(outputs_softmax * outputs_softmax, dim=(2, 3))
                dice_per_sample = 1.0 - torch.mean((2 * intersect + smooth) / (z_sum + y_sum + smooth), dim=1)
                loss_dice = _weighted_sample_mean(
                    dice_per_sample, sample_weights,
                )
            loss = 0.5 * loss_ce + 0.5 * loss_dice

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            lr = args.base_lr * (1.0 - iter_num / max(max_iterations, 1)) ** args.power
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            iter_num += 1
            if writer is not None:
                writer.add_scalar('info/lr', lr, iter_num)
                writer.add_scalar('info/total_loss', loss.item(), iter_num)
                writer.add_scalar('info/loss_ce', loss_ce.item(), iter_num)
                writer.add_scalar('info/loss_dice', loss_dice.item(), iter_num)

            if iter_num % args.print_interval == 0:
                logging.info(
                    'iteration {} : loss : {:.6f}, loss_ce: {:.6f}, loss_dice: {:.6f}'.format(
                        iter_num, loss.item(), loss_ce.item(), loss_dice.item()
                    )
                )

        if (epoch + 1) % args.val_interval == 0 or epoch == args.epoch - 1:
            val_metrics = val_mode_seg(valloader, model, os.path.join(snapshot_path, 'val{}'.format(epoch + 1)), epoch + 1)
            val_dice = float(np.mean(val_metrics[1]))
            logging.info('epoch {} val dice: {:.6f}'.format(epoch + 1, val_dice))
            if val_dice > best_val_dice:
                best_val_dice = val_dice
                save_path = os.path.join(snapshot_path, 'best_model.pth')
                torch.save(model.state_dict(), save_path)
                logging.info('save best model to {}'.format(save_path))

        if (epoch + 1) % args.save_interval == 0 or epoch == args.epoch - 1:
            save_path = os.path.join(snapshot_path, 'last_epoch_{}.pth'.format(epoch + 1))
            torch.save(model.state_dict(), save_path)
            logging.info('save model to {}'.format(save_path))

    # testloader yields 3 scales per sample; use the multi-scale transunet evaluator
    # (the single-scale val_mode_seg only unpacks a 3-tuple and would crash on it).
    val_mode_seg_multi_scale_transunet(
        args, testloader, model,
        os.path.join(snapshot_path, 'test{}'.format(args.epoch)),
        visualize=False,
    )
    if writer is not None:
        writer.close()
    logging.info('Training Finished!')


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_name', type=str, required=True)
    parser.add_argument('--data', type=str, default='isic')
    parser.add_argument('--random_resize', action='store_true')
    parser.add_argument('--isic_root', type=str, default=data_path('GSTransUNet/ISIC2017'))
    parser.add_argument('--tn3k_root', type=str, default=data_path('GSTransUNet/Ultrasound/TN3K/tn3k'))
    parser.add_argument('--crag_root', type=str, default=data_path('Pathology/CRAG'))
    parser.add_argument('--glas_root', type=str, default=data_path('Pathology/GlaS/Warwick_QU_Dataset'))
    parser.add_argument('--lits_root', type=str, default=data_path('GSTransUNet/LITS'))
    parser.add_argument('--ircad_root', type=str, default=data_path('GSTransUNet/3D-IRCADB'))
    parser.add_argument('--lits_empty_frac', type=float, default=0.2)
    parser.add_argument('--lits_val_mod', type=int, default=10)
    parser.add_argument('--lits_mask', choices=['liver', 'tumor'], default='liver')
    parser.add_argument('--lits_empty_weight', type=float, default=None)
    parser.add_argument('--ircad_liver_only', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--shenzhen_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Shenzhen'))
    parser.add_argument('--montgomery_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Montgomery'))
    parser.add_argument('--sz_val_mod', type=int, default=10)
    parser.add_argument('--w', type=int, default=224)
    parser.add_argument('--h', type=int, default=224)
    parser.add_argument('--base_lr', type=float, default=0.01)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--power', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--output_class', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epoch', type=int, default=101)
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--deterministic', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--n_skip', type=int, default=3)
    parser.add_argument('--vit_name', type=str, default='R50-ViT-B_16')
    parser.add_argument('--vit_patches_size', type=int, default=16)
    parser.add_argument('--pretrained_npz', type=str, default=vit_npz_path())
    parser.add_argument('--load_imagenet_pretrain', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--print_interval', type=int, default=20)
    parser.add_argument('--val_interval', type=int, default=1)
    parser.add_argument('--save_interval', type=int, default=50)
    args = parser.parse_args()
    if _is_lits(args):
        if args.lits_empty_weight is None:
            parser.error('--lits_empty_weight is required when --data lits')
        if args.lits_empty_weight < 0:
            parser.error('--lits_empty_weight must be >= 0')
    return args


if __name__ == '__main__':
    train(get_args())



