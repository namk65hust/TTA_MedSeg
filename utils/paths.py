"""Central resolution of dataset roots and pretrained-weight locations.

Every training/eval script used to carry absolute paths baked in from whichever
machine it was written on (``/mnt/disk4/namnp/...`` for data, ``/home/vaipe/...``
for the ViT npz). Those argparse defaults now come from here, so moving the repo
to another box means pointing one environment variable at the data instead of
editing the argparse block of nineteen scripts.

Data root resolution order:
  1. ``$GSTU_DATA_ROOT``
  2. the first entry of :data:`DATA_ROOT_CANDIDATES` that exists
  3. the first entry regardless, so ``--help`` still shows an informative path

The tree under the root is unchanged, e.g. ``<root>/GSTransUNet/ISIC2017``,
``<root>/Pathology/CRAG``, ``<root>/MMWHS/npy``.

ViT npz resolution order:
  1. ``$GSTU_VIT_NPZ``
  2. the first entry of :data:`VIT_NPZ_CANDIDATES` that exists
  3. the repo-local ``pretrained/imagenet21k/R50+ViT-B_16.npz``, so a missing
     file reports the path you are meant to populate.
"""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_ROOT_CANDIDATES = (
    '/mnt/disk1/namnp',
    '/mnt/disk4/namnp',
)


def _resolve_data_root():
    env = os.environ.get('GSTU_DATA_ROOT')
    if env:
        return env.rstrip('/')
    for cand in DATA_ROOT_CANDIDATES:
        if os.path.isdir(cand):
            return cand
    return DATA_ROOT_CANDIDATES[0]


DATA_ROOT = _resolve_data_root()


def data_path(*parts):
    """Join ``parts`` onto the resolved data root."""
    return os.path.join(DATA_ROOT, *parts)


VIT_NPZ_CANDIDATES = (
    os.path.join(REPO_ROOT, 'pretrained', 'imagenet21k', 'R50+ViT-B_16.npz'),
    data_path('vit_checkpoint', 'imagenet21k', 'R50+ViT-B_16.npz'),
    data_path('model', 'vit_checkpoint', 'imagenet21k', 'R50+ViT-B_16.npz'),
)

# Upstream ImageNet-21k weights for R50+ViT-B_16 (jax/vision_transformer release).
VIT_NPZ_URL = 'https://storage.googleapis.com/vit_models/imagenet21k/R50+ViT-B_16.npz'


def vit_npz_path():
    """Path to the R50+ViT-B_16 ImageNet-21k weights.

    Only consulted when a script is asked to initialize from ImageNet
    (``--load_imagenet_pretrain``); phases that warm-start from a checkpoint
    never read it.
    """
    env = os.environ.get('GSTU_VIT_NPZ')
    if env:
        return env
    for cand in VIT_NPZ_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    return VIT_NPZ_CANDIDATES[0]
