import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score

from utils.metrics import cla_evaluate
from utils.runtime import name_list_to_cls_label


def _forward_model(model, data, args=None):
    if args is not None and hasattr(args, 'cls_attention_mode'):
        return model(data, cls_attention_mode=args.cls_attention_mode)
    return model(data)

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


def _augmented_predict(args, model, data):
    rot_90 = torch.rot90(data, 1, [2, 3])
    rot_180 = torch.rot90(data, 2, [2, 3])
    rot_270 = torch.rot90(data, 3, [2, 3])
    hor_flip = torch.flip(data, [-1])
    ver_flip = torch.flip(data, [-2])
    data = torch.cat([data, rot_90, rot_180, rot_270, hor_flip, ver_flip], dim=0)
    data = F.interpolate(data, size=(args.w, args.h), mode='bicubic')
    pred, _, cls_logits, att_maps, _ = _forward_model(model, data, args)
    pred = F.interpolate(pred, size=(args.w, args.h), mode='bicubic')
    pred = pred[0:1] + torch.rot90(pred[1:2], 3, [2, 3]) + torch.rot90(pred[2:3], 2, [2, 3]) + \
        torch.rot90(pred[3:4], 1, [2, 3]) + torch.flip(pred[4:5], [-1]) + torch.flip(pred[5:6], [-2])
    return pred, cls_logits, att_maps, data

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

def val_mode_seg_multi_scale(args, valloader, model, path, test=False, visualize=False, ph2=False, logging=None, cls_dic=None, collect_preds=None):
    dice = []
    sen = []
    spe = []
    acc = []
    jac_score = []

    image_path = os.path.join(path, 'image')
    if not os.path.exists(image_path):
        os.makedirs(image_path, exist_ok=True)
    f = open(os.path.join(image_path, 'result_analysis.txt'), 'w+')
    to_img = transforms.ToPILImage()

    class_0 = [0, 0]
    class_1 = [0, 0]
    cls_correct = 0

    m_gt = []
    m_pred_binary = []
    m_pred_prob = []
    att_collection = []

    for image_index, batch in enumerate(valloader):
        if image_index % 50 == 0:
            print('Val {} / {}'.format(image_index, len(valloader)))

        data0, data1, data2, mask, name = batch
        if getattr(args, 'cls_label_source', 'heuristic') in ('none', 'coarse_mask', 'fg_ratio_label'):
            cls_gt = torch.zeros(len(name), dtype=torch.long).cuda()
        else:
            cls_gt = name_list_to_cls_label(name, cls_dic)

        data0 = data0.cuda()
        data1 = data1.cuda()
        data2 = data2.cuda()
        mask = mask[0].data.numpy()
        val_mask = np.int64(mask > 0)

        model.eval()
        result = 0
        cls_result = 0

        time0 = time.time()
        with torch.no_grad():
            pred, cls_logits, att_maps, last_data = _augmented_predict(args, model, data0)
            now_att_maps = []
            for i in att_maps:
                now_att_maps.append(torch.mean(i[0, ...], 0).cpu())
            att_collection.append(now_att_maps)
            result += pred
            cls_result += cls_logits

            pred, cls_logits, _, last_data = _augmented_predict(args, model, data1)
            result += pred
            cls_result += cls_logits

            pred, cls_logits, _, last_data = _augmented_predict(args, model, data2)
            result += pred
            cls_result += cls_logits

        time1 = time.time()
        if getattr(args, 'print_time', False):
            print(f'time: {time1 - time0}')

        pred = torch.softmax(result, dim=1).cpu().data.numpy()
        pred_arg = np.argmax(pred[0], axis=0)

        now_acc, now_dice, now_sen, now_spe, now_jac, intersection = _seg_metrics(val_mask, pred_arg)
        acc.append(now_acc)
        dice.append(now_dice)
        sen.append(now_sen)
        spe.append(now_spe)
        jac_score.append(now_jac)

        if collect_preds is not None:
            collect_preds[str(name[0])] = (pred_arg.astype(np.uint8), val_mask.astype(np.uint8))

        cls_result = torch.mean(cls_result, 0)
        index = torch.argmax(cls_result).item()
        cls_prob = torch.softmax(cls_result, 0)
        cls_gt_bin = int(cls_gt.item())

        f.write(
            f'Index: {image_index} Dice: {now_dice} JA: {now_jac} '
            f'CLS_PRED: {index} CLS_GT: {cls_gt_bin} CLS_PROB: {str(cls_prob)}\n'
        )

        pred_bin = 1 if index == 1 else 0
        m_gt.append(cls_gt_bin)
        m_pred_binary.append(pred_bin)
        m_pred_prob.append(float(cls_prob[1].cpu().detach()))

        if cls_gt_bin == 1:
            class_1[1] += 1
            if pred_bin == 1:
                class_1[0] += 1
                cls_correct += 1
        else:
            class_0[1] += 1
            if pred_bin == 0:
                class_0[0] += 1
                cls_correct += 1

        index_str = str(int(image_index))
        while len(index_str) < 4:
            index_str = '0' + index_str

        data = last_data[0].cpu()
        img = to_img(data)
        clean_name = name[0].split('.')[0]
        img.save(os.path.join(image_path, '{}.png'.format(clean_name)))
        cv2.imwrite(os.path.join(image_path, '{}_pred.png'.format(clean_name)), pred_arg * 255)
        cv2.imwrite(os.path.join(image_path, '{}_gt.png'.format(clean_name)), val_mask * 255)
        f.write('{} {}\n'.format(index_str, now_dice))

    print('Test class_0: {} / {}'.format(class_0[0], class_0[1]))
    print('Test class_1: {} / {}'.format(class_1[0], class_1[1]))

    total_count = class_0[1] + class_1[1]
    total_acc = cls_correct / total_count if total_count > 0 else 0.0
    positive_recall = class_1[0] / class_1[1] if class_1[1] > 0 else 0.0
    s_acc = 0.0
    print('Classification total acc', total_acc)
    print('Class_1 recall', positive_recall)

    dic = {}
    if len(set(m_gt)) >= 2:
        cls_acc, auc, AP, cls_sens, cls_spec = cla_evaluate(
            np.array(m_gt), np.array(m_pred_binary), np.array(m_pred_prob)
        )
    else:
        cls_acc = total_acc
        auc, AP, cls_sens, cls_spec = 0.0, 0.0, positive_recall, 0.0
    if logging is not None:
        logging.info(f'cls_acc: {cls_acc} | cls_auc: {auc} | cls_AP: {AP} | cls_sens: {cls_sens} | cls_spec: {cls_spec}')

    dic['macc'], dic['mauc'], dic['mAP'], dic['msens'], dic['mspec'], dic['m_gt'], dic['m_pred_binary'], dic['m_pred_prob'] = \
        cls_acc, auc, AP, cls_sens, cls_spec, m_gt, m_pred_binary, m_pred_prob

    dic['sacc'], dic['sauc'], dic['sAP'], dic['ssens'], dic['sspec'] = 0.0, 0.0, 0.0, 0.0, 0.0
    dic['s_gt'], dic['s_pred_binary'], dic['s_pred_prob'] = [], [], []

    f.close()
    print('successfully record!')

    return np.array(acc), np.array(dice), np.array(sen), np.array(spe), np.array(
        jac_score), total_acc, positive_recall, s_acc, dic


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
    with open(record_path, 'w', encoding='utf-8') as f:
        for index, batch in enumerate(testloader):
            if index % 50 == 0:
                print('Val {} / {}'.format(index, len(testloader)))

            data0, data1, data2, mask, name = batch
            data0 = data0.cuda(non_blocking=True).float()
            data1 = data1.cuda(non_blocking=True).float()
            data2 = data2.cuda(non_blocking=True).float()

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
                f.write(f'Index: {index}_{b} Dice: {now_dice} JA: {now_jac} CLS_PRED: -1 CLS_GT: -1 CLS_PROB: -1\n')

                if visualize:
                    img = to_img(last_data[b].cpu())
                    img.save(os.path.join(image_path, f'{clean_name}.png'))
                    cv2.imwrite(os.path.join(image_path, f'{clean_name}_pred.png'), pred_arg * 255)
                    cv2.imwrite(os.path.join(image_path, f'{clean_name}_gt.png'), val_mask * 255)

    if fg_dice:
        print('  [foreground-only] mean Dice over {} fg slices: {:.4f}  (full-set mean {:.4f})'.format(
            len(fg_dice), float(np.mean(fg_dice)), float(np.mean(dice)) if dice else 0.0))
    cls_dic = {
        'macc': -1, 'mauc': -1, 'mAP': -1, 'msens': -1, 'mspec': -1,
        'm_gt': [], 'm_pred_binary': [], 'm_pred_prob': [],
        'sacc': -1, 'sauc': -1, 'sAP': -1, 'ssens': -1, 'sspec': -1,
        's_gt': [], 's_pred_binary': [], 's_pred_prob': [],
    }
    return (
        np.array(acc), np.array(dice), np.array(sen), np.array(spe), np.array(jac_score),
        -1, -1, -1, cls_dic,
    )
