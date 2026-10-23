import csv
import json
import os

import numpy as np
import torch
from PIL import Image

from utils.classification_labels import build_cls_label, IMAGE_MASK_SCORERS
from utils.paths import data_path


def random_resize(args, image, label):
    if not args.random_resize:
        return image, label

    size = [192, 224, 256, 288, 320][np.random.randint(0, 5)]
    image = torch.nn.functional.interpolate(image, (size, size), mode='bilinear')

    label = label.float().unsqueeze(0)
    label = torch.nn.functional.interpolate(label, (size, size), mode='bilinear')
    label = label.squeeze(0)

    label[label >= 0.5] = 1
    label[label < 0.5] = 0

    return image, label


def _first_existing_path(paths):
    for path in paths:
        if path and os.path.exists(path):
            return path
    return None


def _get_original_isic_cls_label(args):
    split_csvs = [
        ('Training_Data', 'ISIC-2017_Training_Part3_GroundTruth.csv'),
        ('Validation_Data', 'ISIC-2017_Validation_Part3_GroundTruth.csv'),
        ('Test_Data', 'ISIC-2017_Test_v2_Part3_GroundTruth.csv'),
    ]
    dic = {}
    checked_paths = []
    for root_subdir, csv_name in split_csvs:
        candidates = [
            os.path.join(args.isic_root, root_subdir, csv_name),
            os.path.join(args.isic_root, csv_name),
        ]
        checked_paths.extend(candidates)
        csv_path = _first_existing_path(candidates)
        if csv_path is None:
            continue
        with open(csv_path, 'r', encoding='utf-8') as csvfile:
            csvreader = csv.reader(csvfile)
            next(csvreader, None)
            for line in csvreader:
                if len(line) < 2:
                    continue
                image_id = os.path.splitext(line[0].strip())[0]
                dic[image_id] = 1 if float(line[1]) == 1 else 0

    if not dic:
        raise FileNotFoundError('Cannot find original ISIC Part3 CSV labels. Tried: {}'.format(checked_paths))
    return dic


def _get_original_ph2_cls_label(args):
    cls_file_txt = data_path('GSTransUNet/PH2/PH2Dataset/PH2_dataset.txt')

    dic = {}
    with open(cls_file_txt, 'r', encoding='utf-8') as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith('#') or 'Name' in line or 'Legends' in line:
                continue
            parts = line.split('||')
            if len(parts) < 4:
                continue
            image_id = parts[1].strip()
            label_token = parts[3].strip()
            if image_id:
                dic[image_id] = 1 if label_token == '2' else 0
    return dic


def _get_image_mask_quantile_labels(args, data_name):
    # Pseudo-CLS labels from image + GT mask, scored by an image+mask heuristic
    # (IMAGE_MASK_SCORERS[cls_heuristic]) per image, then split at a quantile
    # (cls_heuristic_threshold, default 0.5 = median) so the label is balanced.
    # label 1 = LOW score (the harder-to-segment cases).
    score_fn = IMAGE_MASK_SCORERS[getattr(args, 'cls_heuristic', 'lesion_skin_contrast')]
    q = float(getattr(args, 'cls_heuristic_threshold', 0.5))
    scores = {}

    if 'ph' in data_name:
        images_dir = os.path.join(getattr(args, 'ph2_root', ''), 'PH2Dataset_images')
        if os.path.isdir(images_dir):
            for image_id in sorted(os.listdir(images_dir)):
                img_path = os.path.join(images_dir, image_id, f'{image_id}_Dermoscopic_Image', f'{image_id}.bmp')
                mask_path = os.path.join(images_dir, image_id, f'{image_id}_lesion', f'{image_id}_lesion.bmp')
                if not (os.path.exists(img_path) and os.path.exists(mask_path)):
                    continue
                image = np.array(Image.open(img_path).convert('RGB'))
                mask = np.array(Image.open(mask_path).convert('L')) > 0
                scores[image_id] = score_fn(image, mask)

    elif 'isic' in data_name:
        split_cfgs = [
            ('Training_Data', 'ISIC-2017_Training_Data', 'ISIC-2017_Training_Part1_GroundTruth', '_segmentation.png'),
            ('Validation_Data', 'ISIC-2017_Validation_Data', 'ISIC-2017_Validation_Part1_GroundTruth', '_segmentation.png'),
            ('Test_Data', 'ISIC-2017_Test_v2_Data', 'ISIC-2017_Test_v2_Part1_GroundTruth', '_segmentation.png'),
        ]
        for root_subdir, image_dir, mask_dir, mask_suffix in split_cfgs:
            nested_mask_root = os.path.join(args.isic_root, root_subdir, mask_dir)
            direct_mask_root = os.path.join(args.isic_root, mask_dir)
            mask_root = nested_mask_root if os.path.isdir(nested_mask_root) else direct_mask_root
            nested_img_root = os.path.join(args.isic_root, root_subdir, image_dir)
            direct_img_root = os.path.join(args.isic_root, image_dir)
            img_root = nested_img_root if os.path.isdir(nested_img_root) else direct_img_root
            if not os.path.isdir(mask_root) or not os.path.isdir(img_root):
                continue
            for mask_name in os.listdir(mask_root):
                if not mask_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    continue
                image_id = mask_name[:-len(mask_suffix)] if mask_name.endswith(mask_suffix) else os.path.splitext(mask_name)[0]
                img_path = None
                for ext in ('.jpg', '.jpeg', '.png'):
                    cand = os.path.join(img_root, image_id + ext)
                    if os.path.exists(cand):
                        img_path = cand
                        break
                if img_path is None:
                    continue
                mask = np.array(Image.open(os.path.join(mask_root, mask_name)).convert('L')) > 0
                image = np.array(Image.open(img_path).convert('RGB'))
                scores[image_id] = score_fn(image, mask)
    else:
        raise ValueError(f'image+mask heuristic labels unsupported for args.data={args.data}')
    if not scores:
        return {}
    threshold = float(np.quantile(np.array(list(scores.values())), q))
    return {name: int(score <= threshold) for name, score in scores.items()}


def get_cls_label(args):
    # Keep MT's name -> class-label dictionary interface. Labels can come from
    # original dataset annotations, mask heuristics, or be disabled.
    source = getattr(args, 'cls_label_source', 'heuristic')
    data_name = getattr(args, 'data', '').lower()

    if source in ('none', 'coarse_mask', 'fg_ratio_label'):
        # coarse_mask / fg_ratio_label need no name->label dict; their targets are
        # derived from the GT mask on the fly in engine.trainer.
        return {}

    if source == 'heuristic' and getattr(args, 'cls_heuristic', '') in IMAGE_MASK_SCORERS:
        if 'tn3k' in data_name or 'ddti' in data_name or 'crag' in data_name or 'glas' in data_name:
            raise ValueError(
                f"{getattr(args, 'cls_heuristic', '')} is only supported for ISIC/PH2; "
                f"got args.data={args.data}"
            )
        return _get_image_mask_quantile_labels(args, data_name)

    if source == 'origin':
        if 'ph' in data_name:
            return _get_original_ph2_cls_label(args)
        if 'isic' in data_name:
            return _get_original_isic_cls_label(args)
        if 'tn3k' in data_name:
            raise ValueError('TN3K has no original classification ground truth; use --cls_label_source heuristic or none')
        if 'ddti' in data_name:
            raise ValueError('DDTI original classification labels are not used; use --cls_label_source heuristic or none')
        raise ValueError(f'Origin classification labels are unsupported for args.data={args.data}')

    if source == 'heuristic':
        if 'ph' in data_name:
            images_dir = os.path.join(getattr(args, 'ph2_root', ''), 'PH2Dataset_images')
            dic = {}
            if os.path.isdir(images_dir):
                for image_id in sorted(os.listdir(images_dir)):
                    mask_path = os.path.join(images_dir, image_id, f'{image_id}_lesion', f'{image_id}_lesion.bmp')
                    if not os.path.exists(mask_path):
                        continue
                    mask = np.array(Image.open(mask_path).convert('L')) > 0
                    label, _ = build_cls_label(
                        mask,
                        method=getattr(args, 'cls_heuristic', 'fg_ratio'),
                        threshold=getattr(args, 'cls_heuristic_threshold', 0.1),
                    )
                    dic[image_id] = int(label)
            return dic

        elif 'tn3k' in data_name:
            root_path = getattr(args, 'tn3k_root', '')
            split_dirs = [
                ('trainval', 'trainval-mask'),
                ('test', 'test-mask'),
            ]
            dic = {}
            for prefix, mask_dir_name in split_dirs:
                mask_root = os.path.join(root_path, mask_dir_name)
                if not os.path.isdir(mask_root):
                    continue

                for mask_name in sorted(os.listdir(mask_root)):
                    if not mask_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        continue
                    image_id = f'{prefix}_{os.path.splitext(mask_name)[0]}'
                    mask = np.array(Image.open(os.path.join(mask_root, mask_name)).convert('L')) > 0
                    label, _ = build_cls_label(
                        mask,
                        method=getattr(args, 'cls_heuristic', 'fg_ratio'),
                        threshold=getattr(args, 'cls_heuristic_threshold', 0.1),
                    )
                    dic[image_id] = int(label)
            return dic

        elif 'ddti' in data_name:
            root_path = getattr(args, 'ddti_root', '')
            mask_root = os.path.join(root_path, 'p_mask')
            dic = {}
            if os.path.isdir(mask_root):
                for mask_name in sorted(os.listdir(mask_root)):
                    if not mask_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        continue
                    image_id = os.path.splitext(mask_name)[0]
                    mask = np.array(Image.open(os.path.join(mask_root, mask_name)).convert('L')) > 0
                    label, _ = build_cls_label(
                        mask,
                        method=getattr(args, 'cls_heuristic', 'fg_ratio'),
                        threshold=getattr(args, 'cls_heuristic_threshold', 0.1),
                    )
                    dic[image_id] = int(label)
            return dic

        elif 'crag' in data_name:
            root_path = getattr(args, 'crag_root', '')
            dic = {}
            for sub in ('train', 'valid'):
                ann_dir = os.path.join(root_path, sub, 'Annotation')
                if not os.path.isdir(ann_dir):
                    continue
                for mask_name in sorted(os.listdir(ann_dir)):
                    if not mask_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        continue
                    image_id = os.path.splitext(mask_name)[0]
                    mask = np.array(Image.open(os.path.join(ann_dir, mask_name)).convert('L')) > 0
                    label, _ = build_cls_label(
                        mask,
                        method=getattr(args, 'cls_heuristic', 'fg_ratio'),
                        threshold=getattr(args, 'cls_heuristic_threshold', 0.1),
                    )
                    dic[image_id] = int(label)
            return dic

        elif 'glas' in data_name:
            root_path = getattr(args, 'glas_root', '')
            dic = {}
            if os.path.isdir(root_path):
                for mask_name in sorted(os.listdir(root_path)):
                    if not mask_name.lower().endswith('.bmp'):
                        continue
                    stem = os.path.splitext(mask_name)[0]
                    if not stem.endswith('_anno'):
                        continue
                    image_id = stem[:-len('_anno')]
                    mask = np.array(Image.open(os.path.join(root_path, mask_name)).convert('L')) > 0
                    label, _ = build_cls_label(
                        mask,
                        method=getattr(args, 'cls_heuristic', 'fg_ratio'),
                        threshold=getattr(args, 'cls_heuristic_threshold', 0.1),
                    )
                    dic[image_id] = int(label)
            return dic

        elif 'lits' in data_name:
            # CT LiTS source. For liver, fg_ratio comes from the precomputed
            # manifest. For tumor, compute foreground ratio from raw label 2.
            root_path = getattr(args, 'lits_root', '')
            manifest = os.path.join(root_path, 'fg_ratio.json')
            threshold = float(getattr(args, 'cls_heuristic_threshold', 0.15))
            mask_target = getattr(args, 'lits_mask', 'liver')
            dic = {}
            if mask_target == 'tumor':
                mask_root = os.path.join(root_path, 'train_mask')
                if os.path.isdir(mask_root):
                    for mask_name in sorted(os.listdir(mask_root)):
                        if not mask_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                            continue
                        name = os.path.splitext(mask_name)[0]
                        mask = np.array(Image.open(os.path.join(mask_root, mask_name)).convert('L'))
                        ratio = float(np.mean(mask == 2))
                        dic[name] = int(ratio >= threshold)
            elif os.path.exists(manifest):
                with open(manifest, 'r', encoding='utf-8') as f:
                    fg = json.load(f)
                dic = {name: int(float(ratio) >= threshold) for name, ratio in fg.items()}
            return dic

        elif 'ircad' in data_name or '3d' in data_name:
            root_path = getattr(args, 'ircad_root', '')
            manifest = os.path.join(root_path, 'fg_ratio.json')
            threshold = float(getattr(args, 'cls_heuristic_threshold', 0.15))
            dic = {}
            if os.path.exists(manifest):
                with open(manifest, 'r', encoding='utf-8') as f:
                    fg = json.load(f)
                dic = {name: int(float(ratio) >= threshold) for name, ratio in fg.items()}
            return dic

        elif 'shenzhen' in data_name or data_name == 'sz' or 'sz-cxr' in data_name:
            root_path = getattr(args, 'shenzhen_root', '')
            mask_root = os.path.join(root_path, 'mask')
            dic = {}
            if os.path.isdir(mask_root):
                for mask_name in sorted(os.listdir(mask_root)):
                    if not mask_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        continue
                    stem = os.path.splitext(mask_name)[0]
                    image_id = stem[:-len('_mask')] if stem.endswith('_mask') else stem
                    mask = np.array(Image.open(os.path.join(mask_root, mask_name)).convert('L')) > 0
                    label, _ = build_cls_label(
                        mask,
                        method=getattr(args, 'cls_heuristic', 'fg_ratio'),
                        threshold=getattr(args, 'cls_heuristic_threshold', 0.3),
                    )
                    dic[image_id] = int(label)
            return dic

        elif 'montgomery' in data_name or 'mont' in data_name:
            root_path = getattr(args, 'montgomery_root', '')
            mask_root = os.path.join(root_path, 'mask')
            dic = {}
            if os.path.isdir(mask_root):
                for mask_name in sorted(os.listdir(mask_root)):
                    if not mask_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        continue
                    image_id = os.path.splitext(mask_name)[0]
                    mask = np.array(Image.open(os.path.join(mask_root, mask_name)).convert('L')) > 0
                    label, _ = build_cls_label(
                        mask,
                        method=getattr(args, 'cls_heuristic', 'fg_ratio'),
                        threshold=getattr(args, 'cls_heuristic_threshold', 0.3),
                    )
                    dic[image_id] = int(label)
            return dic

        elif 'isic' in data_name:
            split_cfgs = [
                ('Training_Data', 'ISIC-2017_Training_Part1_GroundTruth', '_segmentation.png'),
                ('Validation_Data', 'ISIC-2017_Validation_Part1_GroundTruth', '_segmentation.png'),
                ('Test_Data', 'ISIC-2017_Test_v2_Part1_GroundTruth', '_segmentation.png'),
            ]
            dic = {}
            for root_subdir, mask_dir, mask_suffix in split_cfgs:
                nested_mask_root = os.path.join(args.isic_root, root_subdir, mask_dir)
                direct_mask_root = os.path.join(args.isic_root, mask_dir)
                mask_root = nested_mask_root if os.path.isdir(nested_mask_root) else direct_mask_root
                if not os.path.isdir(mask_root):
                    continue

                for mask_name in os.listdir(mask_root):
                    if not mask_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        continue
                    image_id = mask_name[:-len(mask_suffix)] if mask_name.endswith(mask_suffix) else os.path.splitext(mask_name)[0]
                    mask = np.array(Image.open(os.path.join(mask_root, mask_name)).convert('L')) > 0
                    label, _ = build_cls_label(
                        mask,
                        method=getattr(args, 'cls_heuristic', 'fg_ratio'),
                        threshold=getattr(args, 'cls_heuristic_threshold', 0.1),
                    )
                    dic[image_id] = int(label)
            return dic

        raise ValueError(f'Heuristic classification labels are unsupported for args.data={args.data}')

    raise ValueError(f'Unsupported cls_label_source: {source}')

def name_list_to_cls_label(name_list, label_dic):
    tensor_list = []
    for name in name_list:
        clean_name = os.path.splitext(str(name))[0]
        if clean_name not in label_dic:
            raise KeyError(f'Missing classification label for sample {clean_name}')
        tensor_list.append(int(label_dic[clean_name]))
    return torch.Tensor(tensor_list).long().cuda()
