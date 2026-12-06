import logging
import os
import random
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn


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
    os.makedirs(snapshot_path, exist_ok=False)
    logging.basicConfig(
        filename=os.path.join(snapshot_path, 'log.txt'),
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
        force=True,
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
