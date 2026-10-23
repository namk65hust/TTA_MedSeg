"""Convert the SIFA/PnP-AdaNet preprocessed MM-WHS tfrecords -> per-slice .npy.

Each tfrecord holds one 256x256x3 slice (data_vol) + 256x256x3 label (label_vol);
we keep the CENTER slice image data_vol[:,:,1] (float32) and the center label
label_vol[:,:,1] as a uint8 class map in {0..4} = {bg, AA, LA, LV, MYO}
(the standard MR<->CT cross-modality whole-heart substructure benchmark).

usage: python prep_mmwhs.py <tfs_base> <out_dir>
  tfs_base = .../PnpAda_release_data/train&val  (contains mr_train_tfs/, mr_val_tfs/, ct_val_tfs/)
  out_dir  = .../MMWHS/npy   -> writes <out>/<split>/{imgs,masks}/<name>.npy
"""
import glob
import os
import sys

import numpy as np
from tfrecord.reader import tfrecord_loader

DESC = {'data_vol': 'byte', 'label_vol': 'byte'}
CLASS_NAMES = ['bg', 'AA', 'LA', 'LV', 'MYO']


def convert_split(tfs_dir, out_dir):
    os.makedirs(os.path.join(out_dir, 'imgs'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'masks'), exist_ok=True)
    files = sorted(glob.glob(os.path.join(tfs_dir, '*.tfrecords')))
    n, nfg = 0, 0
    cls_pix = np.zeros(5, dtype=np.int64)
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        for rec in tfrecord_loader(f, None, DESC):
            img = np.frombuffer(rec['data_vol'], dtype=np.float32).reshape(256, 256, 3)[:, :, 1].copy()
            lab = np.frombuffer(rec['label_vol'], dtype=np.float32).reshape(256, 256, 3)[:, :, 1].astype(np.uint8).copy()
            np.save(os.path.join(out_dir, 'imgs', name + '.npy'), img)
            np.save(os.path.join(out_dir, 'masks', name + '.npy'), lab)
            n += 1
            nfg += int((lab > 0).any())
            for c in range(5):
                cls_pix[c] += int((lab == c).sum())
            break
    dist = ' '.join('{}:{:.3f}%'.format(CLASS_NAMES[c], 100.0 * cls_pix[c] / max(1, cls_pix.sum())) for c in range(5))
    print('[{}] {} slices, {} with foreground | pixel dist {}'.format(
        os.path.basename(tfs_dir), n, nfg, dist), flush=True)
    return n


if __name__ == '__main__':
    base, out = sys.argv[1], sys.argv[2]
    total = 0
    for split in ['mr_train_tfs', 'mr_val_tfs', 'ct_val_tfs', 'ct_train_tfs']:
        d = os.path.join(base, split)
        if os.path.isdir(d):
            total += convert_split(d, os.path.join(out, split.replace('_tfs', '')))
    print('DONE, total {} slices -> {}'.format(total, out), flush=True)
