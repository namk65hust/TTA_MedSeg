import logging
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from tensorboardX import SummaryWriter

from dataset import get_data
from utils.learning_rate import adjust_learning_rate, get_current_consistency_weight
from utils.loss import MyLabelSmoothingLoss
from utils.metrics import compute_sdf, dice_loss
from utils.optimizer import get_optim
from utils.prepare import backup, clean, get_month_day
from utils.runtime import get_cls_label, name_list_to_cls_label, random_resize
from utils.validate import val_mode_seg, val_mode_seg_multi_scale

mse_loss = nn.MSELoss()
ce_loss = nn.CrossEntropyLoss()
label_smooth_ce_loss = MyLabelSmoothingLoss(classes=2, smoothing=0.0, dim=1)


def _is_lits(args):
    return 'lits' in getattr(args, 'data', '').lower()


def _weighted_ce_loss(logits, labels, sample_weight=None):
    if sample_weight is None:
        return ce_loss(logits, labels)
    per_pixel = F.cross_entropy(logits, labels, reduction='none')
    per_sample = per_pixel.reshape(per_pixel.shape[0], -1).mean(dim=1)
    return torch.sum(per_sample * sample_weight) / torch.clamp(torch.sum(sample_weight), min=1e-6)


def init_program(args):
    clean(args.exp_name)
    if getattr(args, 'backup_code', False):
        backup(args.exp_name)

    writer = SummaryWriter('./history/{}/'.format(get_month_day()) + args.exp_name)
    logging.basicConfig(filename="./history/{}/{}/log.txt".format(get_month_day(), args.exp_name), level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    if _is_lits(args):
        logging.info('LiTS mask target: {}'.format(args.lits_mask))
        logging.info('LiTS empty-slice weight: {}'.format(args.lits_empty_weight))

    cudnn.enabled = True
    cudnn.benchmark = True
    return writer


def load_stage1_checkpoint(model, ckpt_path):
    if not ckpt_path:
        return

    logging.info('Loading stage-1 checkpoint from {}'.format(ckpt_path))
    checkpoint = torch.load(ckpt_path, map_location='cpu')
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
    logging.info('Stage-1 loaded tensors: {}'.format(len(filtered)))
    logging.info('Stage-1 skipped tensors due to missing key or shape mismatch: {}'.format(len(skipped)))
    if skipped:
        logging.info('First skipped tensors: {}'.format(', '.join(skipped[:20])))
    if missing:
        logging.info('Missing tensors after stage-1 load: {}'.format(', '.join(list(missing)[:20])))
    if unexpected:
        logging.info('Unexpected tensors after stage-1 load: {}'.format(', '.join(list(unexpected)[:20])))


def set_trainable_params(model, modes):
    target_model = model.module if isinstance(model, nn.DataParallel) else model
    modes = set(modes)
    for param in target_model.parameters():
        param.requires_grad = False

    if 'full' in modes:
        for param in target_model.parameters():
            param.requires_grad = True
        return

    prefix_map = {
        'new_heads': [
            'transformer.embeddings.cls_token',
            'head',
            'coarse_head',
            'fg_ratio_head',
            'dual_task_segmentation_head',
            'deep_supervision_segmentation_head',
        ],
        'encoder': ['transformer'],
        'decoder': ['decoder'],
        'seg_head': ['segmentation_head'],
        'cls_head': ['transformer.embeddings.cls_token', 'head'],
        'dual_head': ['dual_task_segmentation_head'],
        'ds_head': ['deep_supervision_segmentation_head'],
    }

    prefixes = []
    for mode in modes:
        prefixes.extend(prefix_map.get(mode, []))

    for name, param in target_model.named_parameters():
        if any(name.startswith(prefix) for prefix in prefixes):
            param.requires_grad = True

    if 'affine' in modes:
        affine_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm, nn.GroupNorm)
        for module in target_model.modules():
            if isinstance(module, affine_types):
                if getattr(module, 'weight', None) is not None:
                    module.weight.requires_grad = True
                if getattr(module, 'bias', None) is not None:
                    module.bias.requires_grad = True


def log_trainable_params(model):
    target_model = model.module if isinstance(model, nn.DataParallel) else model
    total = sum(p.numel() for p in target_model.parameters())
    trainable = sum(p.numel() for p in target_model.parameters() if p.requires_grad)
    names = [name for name, p in target_model.named_parameters() if p.requires_grad]
    logging.info('Trainable params -> total: {} | trainable: {} | frozen: {}'.format(total, trainable, total - trainable))
    logging.info('Trainable tensors: {}'.format(len(names)))
    logging.info('First trainable params: {}'.format(', '.join(names[:20])))


def collect_heuristic_distribution(dataset, args):
    if args.cls_label_source == 'none':
        logging.info('Classification labels disabled: cls_label_source=none')
        return
    if args.cls_label_source == 'coarse_mask':
        logging.info('CLS pseudo-label: coarse_mask (8x8 foreground map downsampled from GT masks)')
        return
    if args.cls_label_source == 'fg_ratio_label':
        logging.info('CLS pseudo-label: fg_ratio_label (10-class fg-ratio bucket floor(fg*10), from GT masks)')
        return
    label_map = get_cls_label(args)
    values = list(label_map.values())
    source = args.cls_label_source
    logging.info(
        '{} cls labels -> method: {}, threshold: {}, zeros: {}, ones: {}'.format(
            source,
            getattr(args, 'cls_heuristic', 'none'),
            getattr(args, 'cls_heuristic_threshold', 0.0),
            values.count(0),
            values.count(1),
        )
    )


def parse_cls_label(batch, args, label_dic):
    if args.cls_label_source in ('none', 'coarse_mask', 'fg_ratio_label'):
        return torch.zeros(batch[0].shape[0], dtype=torch.long).cuda()
    return name_list_to_cls_label(batch[-1], label_dic)


def trainer(args, model):
    writer = init_program(args)
    load_stage1_checkpoint(model, args.stage1_pth)
    set_trainable_params(model, args.train_mode_params)
    log_trainable_params(model)

    optimizer = get_optim(args, filter(lambda p: p.requires_grad, model.parameters()))
    dataloader_group = get_data(args)
    trainloader = dataloader_group['trainloader']
    valloader = dataloader_group['valloader']
    testloader = dataloader_group['testloader']
    args.trainloader_len = len(trainloader)
    if getattr(args, 'max_iter', 0) <= 0:
        args.max_iter = args.epoch * len(trainloader)

    label_dic = get_cls_label(args)
    collect_heuristic_distribution(trainloader.dataset, args)

    best_val_dice = 0.0
    iter_num = 0
    for epoch in range(args.epoch):
        for i_iter, batch in enumerate(trainloader):
            test_flag = False
            if test_flag:
                print('*** Only Test ***')
                break
            test_flag = False

            model.train()
            images, labels = batch[0], batch[1]

            images, labels = random_resize(args, images, labels)

            images = images.cuda()
            labels = labels.cuda().squeeze(1).long()
            cls_label = parse_cls_label(batch, args, label_dic)

            optimizer.zero_grad()
            lr = adjust_learning_rate(args, optimizer, iter_num)
            preds, dt_preds, cls_logits, attention_maps, ds_mask_logits, coarse_logits, fg_ratio_logits = model(
                images, cls_attention_mode=args.cls_attention_mode, return_coarse=True
            )

            supervised_bs = int(args.batch_size / 2)
            supervised_weights = None
            if _is_lits(args):
                supervised_labels = labels[:supervised_bs]
                empty = supervised_labels.float().sum(dim=(1, 2)) == 0
                supervised_weights = torch.ones(supervised_labels.shape[0], dtype=torch.float32, device=labels.device)
                supervised_weights[empty] = float(args.lits_empty_weight)

            ### attention loss
            last_att_maps = attention_maps[0]
            last_att_maps = last_att_maps[:supervised_bs, ...]
            token_size = int(np.sqrt(last_att_maps.shape[-1] - 1))
            last_att_maps = torch.mean(last_att_maps, 1)[:, 0, 1:].view(supervised_bs, token_size, token_size)
            labels_resize = F.interpolate(labels.unsqueeze(1).float(), size=(token_size, token_size), mode='nearest')[:supervised_bs]
            labels_resize = labels_resize.squeeze(1)
            attention_loss = ((1 - labels_resize) * last_att_maps).sum()

            ### cls seg consistency loss
            last_att_maps = attention_maps[-1]
            last_att_maps = torch.mean(last_att_maps, 1)[:, 0, 1:]
            last_att_maps = last_att_maps * (1 / (last_att_maps.sum() + 1e-3))
            preds_resize = F.interpolate(preds[:, 1, ...].unsqueeze(1), size=(token_size, token_size), mode='bilinear', align_corners=False)
            preds_resize = preds_resize.squeeze(1).view(images.shape[0], -1)
            preds_resize = torch.softmax(preds_resize, 1)
            cs_loss = ((last_att_maps - preds_resize) * (last_att_maps - preds_resize)).sum()

            ### activate consistent loss
            preds_softmax = torch.softmax(preds, 1)
            preds_resize = F.interpolate(preds_softmax[:, 1, ...].unsqueeze(1), size=(token_size, token_size), mode='bilinear', align_corners=False)
            preds_resize = preds_resize.squeeze(1).view(images.shape[0], -1)
            ac_loss = - (last_att_maps * preds_resize).sum()

            ### deep supervision loss
            label_resize = F.interpolate(labels.unsqueeze(1).float(), size=(token_size, token_size), mode='nearest')
            label_resize = label_resize.squeeze(1).long()
            deep_loss_seg = _weighted_ce_loss(
                ds_mask_logits[:supervised_bs, ...],
                label_resize[:supervised_bs, ...],
                supervised_weights,
            )

            ### sdf seg dice loss
            with torch.no_grad():
                gt_dis = compute_sdf(labels[:supervised_bs].detach().cpu().numpy(), dt_preds[:supervised_bs, 0, ...].shape)
                gt_dis = torch.from_numpy(gt_dis).float().cuda()
            if supervised_weights is None:
                loss_sdf = mse_loss(dt_preds[:supervised_bs, 0, ...], gt_dis)
            else:
                sdf_per_sample = ((dt_preds[:supervised_bs, 0, ...] - gt_dis) ** 2).reshape(supervised_bs, -1).mean(dim=1)
                loss_sdf = torch.sum(sdf_per_sample * supervised_weights) / torch.clamp(torch.sum(supervised_weights), min=1e-6)
            loss_seg = _weighted_ce_loss(preds[:supervised_bs, ...], labels[:supervised_bs, ...], supervised_weights)
            loss_label_smooth_ce_seg = label_smooth_ce_loss(
                preds[:supervised_bs, ...],
                labels[:supervised_bs, ...],
                sample_weight=supervised_weights,
            )
            if supervised_weights is None:
                loss_seg_dice = dice_loss(preds[:supervised_bs, 0, :, :], labels[:supervised_bs] == 0)
            else:
                dice_score = preds[:supervised_bs, 0, :, :]
                dice_target = (labels[:supervised_bs] == 0).float()
                smooth = 1e-5
                score_flat = dice_score.reshape(supervised_bs, -1)
                target_flat = dice_target.reshape(supervised_bs, -1)
                intersect = torch.sum(score_flat * target_flat, dim=1)
                y_sum = torch.sum(target_flat * target_flat, dim=1)
                z_sum = torch.sum(score_flat * score_flat, dim=1)
                dice_per_sample = 1.0 - (2 * intersect + smooth) / (z_sum + y_sum + smooth)
                loss_seg_dice = torch.sum(dice_per_sample * supervised_weights) / torch.clamp(torch.sum(supervised_weights), min=1e-6)
            dis_to_mask = torch.sigmoid(-1500 * dt_preds)

            ### cls loss  (binary fg-ratio CLS, or spatial 8x8 coarse-mask pseudo-label)
            if args.cls_label_source == 'none':
                cls_loss = preds.sum() * 0.0
            elif args.cls_label_source == 'coarse_mask':
                # target = supervised GT masks downsampled to 8x8 (cell = 1 if >=50% foreground)
                coarse_gt = F.adaptive_avg_pool2d(
                    labels[:supervised_bs].unsqueeze(1).float(), (8, 8)
                ).squeeze(1)
                coarse_gt = (coarse_gt >= 0.5).long()
                cls_loss = ce_loss(coarse_logits[:supervised_bs], coarse_gt)
            elif args.cls_label_source == 'fg_ratio_label':
                # target = fg-ratio bucket, class = floor(fg*10) in {0..9} (10-class CE)
                fg_frac = labels[:supervised_bs].float().mean(dim=(1, 2))
                fg_class = torch.clamp((fg_frac * 10).floor().long(), 0, 9)
                cls_loss = ce_loss(fg_ratio_logits[:supervised_bs], fg_class)
            else:
                cls_loss = ce_loss(cls_logits, cls_label)

            ### consistency loss
            consistency_loss = torch.mean((torch.cat((1 - dis_to_mask, dis_to_mask), 1) - preds) ** 2)
            consistency_weight = get_current_consistency_weight(epoch)

            ### calculate the total loss function: same MT train_mode logic
            if args.train_mode == 'seg_only':
                loss = loss_label_smooth_ce_seg
            elif args.train_mode == 'cls_only':
                loss = cls_loss
            elif args.train_mode == 'seg+cls':
                if iter_num <= args.cls_late:
                    loss = loss_label_smooth_ce_seg
                else:
                    loss = loss_label_smooth_ce_seg + args.cls_weight * cls_loss
            elif args.train_mode == 'seg+dual':
                loss = loss_label_smooth_ce_seg + consistency_weight * consistency_loss + args.consis_weight * loss_sdf
            elif args.train_mode == 'seg+cls+dual':
                if iter_num <= args.cls_late:
                    loss = loss_label_smooth_ce_seg + consistency_weight * consistency_loss + args.consis_weight * loss_sdf
                else:
                    loss = loss_label_smooth_ce_seg + consistency_weight * consistency_loss + args.consis_weight * loss_sdf + args.cls_weight * cls_loss
            else:
                raise ValueError(f'Unsupported train_mode: {args.train_mode}')

            if args.att_loss != 0:
                loss += args.att_loss * attention_loss
            if args.cs_loss != 0:
                loss += args.cs_loss * cs_loss
            if args.ds != 0:
                loss += args.ds * deep_loss_seg
            if args.ac_loss != 0:
                loss += args.ac_loss * ac_loss

            if torch.isnan(loss):
                continue

            iter_num += 1
            loss.backward()
            optimizer.step()

            writer.add_scalar('lr', lr, iter_num)
            writer.add_scalar('loss/loss', loss, iter_num)
            writer.add_scalar('loss/loss_seg', loss_seg, iter_num)
            writer.add_scalar('loss/loss_dice', loss_seg_dice, iter_num)
            writer.add_scalar('loss/loss_label_smooth_ce_seg', loss_label_smooth_ce_seg, iter_num)
            writer.add_scalar('loss/loss_hausdorff', loss_sdf, iter_num)
            writer.add_scalar('loss/consistency_weight', consistency_weight, iter_num)
            writer.add_scalar('loss/consistency_loss', consistency_loss, iter_num)
            writer.add_scalar('loss/cls_loss', cls_loss, iter_num)
            writer.add_scalar('loss/att_loss', attention_loss, iter_num)
            writer.add_scalar('loss/cs_loss', cs_loss, iter_num)
            writer.add_scalar('loss/ds_loss', deep_loss_seg, iter_num)
            writer.add_scalar('loss/ac_loss', ac_loss, iter_num)

            if iter_num % args.print_interval == 0:
                logging.info(
                    'iteration %d : loss : %f, loss_consis: %f, loss_seg_ce: %f,  loss_haus: %f, loss_dice: %f, loss_cls: %f, att_loss: %f, cs_loss: %f, ds_loss: %f, ac_loss: %f' %
                    (iter_num, loss.item(), consistency_loss.item(), loss_seg.item(), loss_sdf.item(), loss_seg_dice.item(),
                     cls_loss.item(), attention_loss.item(), cs_loss.item(), deep_loss_seg.item(), ac_loss.item())
                )

        if not test_flag:
            with torch.no_grad():
                print('start val!')
                [vacc, vdice, vsen, vspe, vjac_score] = val_mode_seg(valloader, model, './history/{}/'.format(
                    get_month_day()) + args.exp_name, epoch)
                logging.info("val%d: vacc=%f, vdice=%f, vsensitivity=%f, vspecifity=%f, vjac=%f \n" %
                             (epoch, np.nanmean(vacc), np.nanmean(vdice), np.nanmean(vsen), np.nanmean(vspe),
                              np.nanmean(vjac_score)))

                writer.add_scalar('val/vacc', np.nanmean(vacc), epoch)
                writer.add_scalar('val/vdice', np.nanmean(vdice), epoch)
                writer.add_scalar('val/vsen', np.nanmean(vsen), epoch)
                writer.add_scalar('val/vspe', np.nanmean(vspe), epoch)
                writer.add_scalar('val/vjac_score', np.nanmean(vjac_score), epoch)
                if np.nanmean(vdice) > best_val_dice:
                    best_val_dice = np.nanmean(vdice)
                    save_path = os.path.join('.', 'history', get_month_day(), args.exp_name, 'best_model.pth')
                    torch.save(model.state_dict(), save_path)
                    logging.info('save best model to {}'.format(save_path))

        with torch.no_grad():
            print('start test!')
            [tacc, tdice, tsen, tspe, tjac_score, total_acc, m_acc, s_acc, dic] = val_mode_seg_multi_scale(
                args,
                testloader,
                model,
                './history/{}/'.format(get_month_day()) + args.exp_name,
                test=True,
                logging=logging,
                cls_dic=label_dic,
            )
            logging.info("test%d: tacc=%f, tdice=%f, tsensitivity=%f, tspecifity=%f, tjac=%f \n" %
                         (epoch, np.nanmean(tacc), np.nanmean(tdice), np.nanmean(tsen), np.nanmean(tspe),
                          np.nanmean(tjac_score)))
            logging.info("cls_acc=%f, class_1_recall=%f" % (total_acc, m_acc))

        if (epoch + 1) % args.save_interval == 0 or epoch == args.epoch - 1:
            save_path = os.path.join('.', 'history', get_month_day(), args.exp_name, 'last_epoch_{}.pth'.format(epoch + 1))
            torch.save(model.state_dict(), save_path)
            logging.info('save model to {}'.format(save_path))

    writer.close()
    logging.info('Phase-2 training finished!')
