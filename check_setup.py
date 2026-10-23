"""Preflight check: environment, GPUs, dataset roots, pretrained weights.

Run this before a training/adaptation session to catch a missing dataset or a
stale path up front instead of thirty seconds into a job.

  python check_setup.py            # everything
  python check_setup.py isic ph2   # only the named datasets

Exit code is 0 when every checked dataset root resolves, 1 otherwise.
"""
import argparse
import importlib
import os
import sys

from utils.paths import DATA_ROOT, data_path, vit_npz_path, VIT_NPZ_URL

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# name -> (argparse flag, path relative to the data root, subdirectories that must exist)
DATASETS = {
    'isic':       ('--isic_root',       'GSTransUNet/ISIC2017',                          ['Training_Data', 'Test_Data', 'Validation_Data']),
    'ph2':        ('--ph2_root',        'GSTransUNet/PH2/PH2Dataset',                    ['PH2Dataset_images']),
    'tn3k':       ('--tn3k_root',       'GSTransUNet/Ultrasound/TN3K/tn3k',              ['trainval-image', 'trainval-mask', 'test-image', 'test-mask']),
    'ddti':       ('--ddti_root',       'GSTransUNet/Ultrasound/DDTI/2_preprocessed_data/stage1', ['p_image', 'p_mask']),
    'shenzhen':   ('--shenzhen_root',   'GSTransUNet/ChestX-ray/Shenzhen',               ['images', 'mask']),
    'montgomery': ('--montgomery_root', 'GSTransUNet/ChestX-ray/Montgomery',             ['img', 'mask']),
    'crag':       ('--crag_root',       'Pathology/CRAG',                                ['train', 'valid']),
    'glas':       ('--glas_root',       'Pathology/GlaS/Warwick_QU_Dataset',             []),
    'lits':       ('--lits_root',       'GSTransUNet/LITS',                              ['train_image', 'train_mask']),
    'ircad':      ('--ircad_root',      'GSTransUNet/3D-IRCADB',                         ['test_image', 'test_mask']),
    'mmwhs':      ('--mmwhs_root',      'MMWHS/npy',                                     ['ct_train', 'ct_val', 'mr_train', 'mr_val']),
    'mmwhs_nii':  ('--mmwhs_nii_root',  'MMWHS/test_nii',                                []),
}

REQUIRED_MODULES = ['torch', 'torchvision', 'numpy', 'cv2', 'skimage', 'sklearn',
                    'scipy', 'medpy', 'SimpleITK', 'ml_collections', 'tensorboardX', 'h5py', 'PIL']
OPTIONAL_MODULES = {'matplotlib': 'figures/plot_*.py only'}

OK, BAD, WARN = '  ok  ', ' FAIL ', ' warn '


def check_env():
    print('== environment ==')
    print('  python      {}'.format(sys.version.split()[0]))
    print('  interpreter {}'.format(sys.executable))
    ok = True
    for m in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(m)
            print('{}{:<14} {}'.format(OK, m, getattr(mod, '__version__', '?')))
        except ImportError:
            print('{}{:<14} not installed'.format(BAD, m))
            ok = False
    for m, why in OPTIONAL_MODULES.items():
        try:
            mod = importlib.import_module(m)
            print('{}{:<14} {}'.format(OK, m, getattr(mod, '__version__', '?')))
        except ImportError:
            print('{}{:<14} not installed ({})'.format(WARN, m, why))
    return ok


def check_cuda():
    print('\n== gpu ==')
    import torch
    if not torch.cuda.is_available():
        print('{}CUDA unavailable - every script builds the model with .cuda() and will crash'.format(BAD))
        return False
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    print('  CUDA_VISIBLE_DEVICES={}'.format(visible if visible is not None else '<unset: all GPUs>'))
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        print('{}cuda:{} {:<22} {:.1f}/{:.1f} GiB free'.format(
            OK, i, torch.cuda.get_device_name(i), free / 2**30, total / 2**30))
    return True


def check_data(names):
    print('\n== dataset roots (DATA_ROOT={}) =='.format(DATA_ROOT))
    if not os.path.isdir(DATA_ROOT):
        print('{}data root does not exist. Set GSTU_DATA_ROOT=/path/to/data'.format(BAD))
    ok = True
    for name in names:
        flag, rel, subdirs = DATASETS[name]
        root = data_path(rel)
        if not os.path.isdir(root):
            print('{}{:<11} {}  (pass {} to override)'.format(BAD, name, root, flag))
            ok = False
            continue
        missing = [d for d in subdirs if not os.path.isdir(os.path.join(root, d))]
        if missing:
            print('{}{:<11} {}  missing subdirs: {}'.format(BAD, name, root, ', '.join(missing)))
            ok = False
        else:
            print('{}{:<11} {}'.format(OK, name, root))
    return ok


def check_weights():
    print('\n== pretrained weights ==')
    npz = vit_npz_path()
    if os.path.isfile(npz):
        print('{}R50+ViT-B_16 {}  ({:.0f} MiB)'.format(OK, npz, os.path.getsize(npz) / 2**20))
    else:
        print('{}R50+ViT-B_16 not found; expected at {}'.format(WARN, npz))
        print('         Only needed with --load_imagenet_pretrain (TransUNet phase 1, prep-TransUNet).')
        print('         Fetch:  mkdir -p {} && curl -L -o "{}" {}'.format(
            os.path.dirname(npz), npz, VIT_NPZ_URL))
    # The ResNet50-UNet encoder pulls IMAGENET1K_V2 through the torch hub cache.
    hub = os.environ.get('TORCH_HOME', os.path.expanduser('~/.cache/torch'))
    ckpt_dir = os.path.join(hub, 'hub', 'checkpoints')
    r50 = [f for f in os.listdir(ckpt_dir) if f.startswith('resnet50')] if os.path.isdir(ckpt_dir) else []
    if r50:
        print('{}resnet50     cached: {}'.format(OK, ', '.join(r50)))
    else:
        print('{}resnet50     not in the torch hub cache ({}); the first UNet run downloads it'.format(WARN, ckpt_dir))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('datasets', nargs='*',
                   help='datasets to check, any of: {} (default: all)'.format(', '.join(sorted(DATASETS))))
    a = p.parse_args()
    unknown = [d for d in a.datasets if d not in DATASETS]
    if unknown:
        p.error('unknown dataset(s): {}. Choose from: {}'.format(
            ', '.join(unknown), ', '.join(sorted(DATASETS))))
    names = a.datasets or sorted(DATASETS)

    env_ok = check_env()
    cuda_ok = check_cuda()
    data_ok = check_data(names)
    check_weights()

    print('\n== summary ==')
    print('  environment: {}'.format('ok' if env_ok else 'MISSING PACKAGES'))
    print('  gpu:         {}'.format('ok' if cuda_ok else 'UNAVAILABLE'))
    print('  data:        {}'.format('ok' if data_ok else 'MISSING ROOTS'))
    return 0 if (env_ok and cuda_ok and data_ok) else 1


if __name__ == '__main__':
    sys.exit(main())
