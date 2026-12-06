import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score

def _forward_logits(model, data):
    output = model(data)
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def _safe_div(numerator, denominator):
    return numerator / denominator if denominator != 0 else 0.0


def _seg_metrics(val_mask, pred_arg):
    y_true_f = val_mask.reshape(val_mask.shape[0] * val_mask.shape[1], order='F')
    y_pred_f = pred_arg.reshape(pred_arg.shape[0] * pred_arg.shape[1], order='F')

    intersection = float(np.sum(y_true_f * y_pred_f))
    union = np.sum(y_true_f) + np.sum(y_pred_f) - intersection
    intersection0 = float(np.sum((1 - y_true_f) * (1 - y_pred_f)))

    dice = _safe_div(2. * intersection, np.sum(y_true_f) + np.sum(y_pred_f))
    sen = _safe_div(intersection, np.sum(y_true_f))
    spe = _safe_div(intersection0, np.sum(1 - y_true_f))
    acc = accuracy_score(y_true_f, y_pred_f)
    jac = _safe_div(intersection, union)
    return acc, dice, sen, spe, jac, intersection


def _augmented_predict_transunet(args, model, data):
    # 6-view flip/rot TTA. Generalized to a batch of B slices ([B,3,H,W]): the 6 views are
    # stacked as 6 contiguous B-blocks ([6B,...]) so B=1 is byte-identical to the original.
    B = data.shape[0]
    rot_90 = torch.rot90(data, 1, [2, 3])
    rot_180 = torch.rot90(data, 2, [2, 3])
    rot_270 = torch.rot90(data, 3, [2, 3])
    hor_flip = torch.flip(data, [-1])
    ver_flip = torch.flip(data, [-2])
    data = torch.cat([data, rot_90, rot_180, rot_270, hor_flip, ver_flip], dim=0)
    data = F.interpolate(data, size=(args.w, args.h), mode='bicubic')

    pred = _forward_logits(model, data)
    pred = F.interpolate(pred, size=(args.w, args.h), mode='bicubic')
    p0, p1, p2, p3, p4, p5 = (pred[0:B], pred[B:2 * B], pred[2 * B:3 * B],
                              pred[3 * B:4 * B], pred[4 * B:5 * B], pred[5 * B:6 * B])
    pred = p0 + torch.rot90(p1, 3, [2, 3]) + torch.rot90(p2, 2, [2, 3]) + \
        torch.rot90(p3, 1, [2, 3]) + torch.flip(p4, [-1]) + torch.flip(p5, [-2])
    return pred, data


def val_mode_seg(valloader, model, path, epoch, test=False, visualize=False):
    dice = []
    sen = []
    spe = []
    acc = []
    jac_score = []

    if visualize:
        image_path = os.path.join(path, 'image')
        os.makedirs(image_path, exist_ok=True)
        f = open(os.path.join(image_path, 'record_dice.txt'), 'w+')
        to_img = transforms.ToPILImage()

    for index, batch in enumerate(valloader):
        if index % 50 == 0:
            print('Val {} / {}'.format(index, len(valloader)))

        data, mask, name = batch
        data = data.cuda()
        mask = mask[0].data.numpy()
        val_mask = np.int64(mask > 0)

        model.eval()

        with torch.no_grad():
            if test:
                rot_90 = torch.rot90(data, 1, [2, 3])
                rot_180 = torch.rot90(data, 2, [2, 3])
                rot_270 = torch.rot90(data, 3, [2, 3])
                hor_flip = torch.flip(data, [-1])
                ver_flip = torch.flip(data, [-2])
                data = torch.cat([data, rot_90, rot_180, rot_270, hor_flip, ver_flip], dim=0)
                pred = _forward_logits(model, data)
                pred = pred[0:1] + torch.rot90(pred[1:2], 3, [2, 3]) + torch.rot90(pred[2:3], 2, [2, 3]) + \
                    torch.rot90(pred[3:4], 1, [2, 3]) + torch.flip(pred[4:5], [-1]) + torch.flip(pred[5:6], [-2])
            else:
                pred = _forward_logits(model, data)

        pred = torch.softmax(pred, dim=1).cpu().data.numpy()
        pred_arg = np.argmax(pred[0], axis=0)

        now_acc, now_dice, now_sen, now_spe, now_jac, intersection = _seg_metrics(val_mask, pred_arg)
        acc.append(now_acc)
        dice.append(now_dice)
        sen.append(now_sen)
        spe.append(now_spe)
        jac_score.append(now_jac)

        index_str = str(index)
        while len(index_str) < 4:
            index_str = '0' + index_str

        if visualize:
            data = data[0].cpu()
            img = to_img(data)
            img.save(os.path.join(image_path, '{}.jpg'.format(index_str)))
            cv2.imwrite(os.path.join(image_path, '{}_pred.jpg'.format(index_str)), pred_arg * 255)
            cv2.imwrite(os.path.join(image_path, '{}_gt.jpg'.format(index_str)), val_mask * 255)
            f.write('{} {}\n'.format(index_str, now_dice))

    if visualize:
        f.close()
    return np.array(acc), np.array(dice), np.array(sen), np.array(spe), np.array(jac_score)


def val_mode_seg_multi_scale_transunet(args, testloader, model, path, visualize=True, collect_preds=None):
    acc = []
    dice = []
    sen = []
    spe = []
    jac_score = []
    fg_dice = []   # per-slice Dice restricted to slices whose GT has foreground (for empty-heavy sets like MM-WHS)

    image_path = os.path.join(path, 'image')
    os.makedirs(image_path, exist_ok=True)
    record_path = os.path.join(image_path, 'result_analysis.txt')
    to_img = transforms.ToPILImage()

    model.eval()
    device = next(model.parameters()).device
    with open(record_path, 'w', encoding='utf-8') as f:
        for index, batch in enumerate(testloader):
            if index % 50 == 0:
                print('Val {} / {}'.format(index, len(testloader)))

            data0, data1, data2, mask, name = batch
            data0 = data0.to(device, non_blocking=True).float()
            data1 = data1.to(device, non_blocking=True).float()
            data2 = data2.to(device, non_blocking=True).float()

            # Image-level adapters prepare once, then reuse state across evaluation views.
            if hasattr(model, 'prepare_sample'):
                model.prepare_sample(data0)

            with torch.no_grad():
                result = 0
                pred, last_data = _augmented_predict_transunet(args, model, data0)
                result += pred
                pred, last_data = _augmented_predict_transunet(args, model, data1)
                result += pred
                pred, last_data = _augmented_predict_transunet(args, model, data2)
                result += pred

            pred_prob = torch.softmax(result, dim=1).cpu().data.numpy()
            # Loop over the batch of slices (B=1 -> identical to the original per-slice path).
            for b in range(pred_prob.shape[0]):
                val_mask = np.int64(mask[b].data.numpy() > 0)
                pred_arg = np.argmax(pred_prob[b], axis=0)

                now_acc, now_dice, now_sen, now_spe, now_jac, _ = _seg_metrics(val_mask, pred_arg)
                acc.append(now_acc)
                dice.append(now_dice)
                sen.append(now_sen)
                spe.append(now_spe)
                jac_score.append(now_jac)
                if val_mask.sum() > 0:
                    fg_dice.append(now_dice)

                if collect_preds is not None:
                    collect_preds[str(name[b])] = (pred_arg.astype(np.uint8), val_mask.astype(np.uint8))

                clean_name = name[b].split('.')[0]
                f.write(f'{name[b]} Dice: {now_dice} Jaccard: {now_jac}\n')

                if visualize:
                    img = to_img(last_data[b].cpu())
                    img.save(os.path.join(image_path, f'{clean_name}.png'))
                    cv2.imwrite(os.path.join(image_path, f'{clean_name}_pred.png'), pred_arg * 255)
                    cv2.imwrite(os.path.join(image_path, f'{clean_name}_gt.png'), val_mask * 255)

    if fg_dice:
        print('  [foreground-only] mean Dice over {} fg slices: {:.4f}  (full-set mean {:.4f})'.format(
            len(fg_dice), float(np.mean(fg_dice)), float(np.mean(dice)) if dice else 0.0))
    return np.array(acc), np.array(dice), np.array(sen), np.array(spe), np.array(jac_score)
