"""Dataset and pretrained weight locations shared by training and evaluation."""
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def data_path(*parts):
    root = Path(os.environ.get('GSTU_DATA_ROOT', ROOT / 'data')).expanduser()
    return str(root.joinpath(*parts))


def vit_npz_path():
    default = ROOT / 'pretrained' / 'imagenet21k' / 'R50+ViT-B_16.npz'
    return str(Path(os.environ.get('GSTU_VIT_NPZ', default)).expanduser())


DATASETS = {
    'isic': 'GSTransUNet/ISIC2017',
    'ph2': 'GSTransUNet/PH2/PH2Dataset',
    'tn3k': 'GSTransUNet/Ultrasound/TN3K/tn3k',
    'ddti': 'GSTransUNet/Ultrasound/DDTI/2_preprocessed_data/stage1',
    'shenzhen': 'GSTransUNet/ChestX-ray/Shenzhen',
    'montgomery': 'GSTransUNet/ChestX-ray/Montgomery',
    'crag': 'Pathology/CRAG',
    'glas': 'Pathology/GlaS/Warwick_QU_Dataset',
    'lits': 'GSTransUNet/LITS',
    'ircad': 'GSTransUNet/3D-IRCADB',
    'mmwhs': 'MMWHS/npy',
    'mmwhs_nii': 'MMWHS/test_nii',
}


def add_data_paths(parser):
    for name, path in DATASETS.items():
        parser.add_argument(f'--{name}_root', default=data_path(path))
