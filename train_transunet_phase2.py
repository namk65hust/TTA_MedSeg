import os
import sys
import torch
import argparse
import warnings
warnings.filterwarnings("ignore")

from engine import trainer
from utils.paths import data_path, vit_npz_path

## get config
parser = argparse.ArgumentParser()
parser.add_argument('--exp_name', type=str, required=True)
parser.add_argument('--data', type=str, default='isic')
parser.add_argument('--optimizer', type=str, default='adam')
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
parser.add_argument('--base_lr', type=float, default=0.00001)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--power', type=float, default=0.9)
parser.add_argument('--weight_decay', type=float, default=0.0005)
parser.add_argument('--output_class', type=int, default=2)
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--epoch', type=int, default=101)
parser.add_argument('--label_data', type=int, default=2000)
parser.add_argument('--unlabel_data', type=int, default=1320)
parser.add_argument('--max_iter', type=int, default=40000)
parser.add_argument('--consis_weight', type=float, default=5.0)
parser.add_argument('--cls_weight', type=float, default=0.25)
parser.add_argument('--cls_late', type=int, default=-1)
parser.add_argument('--att_loss', type=float, default=0.0)
parser.add_argument('--cs_loss', type=float, default=0.0)
parser.add_argument('--ac_loss', type=float, default=0.0)
parser.add_argument('--ds', type=float, default=0.0)
parser.add_argument('--print_time', action='store_true')
parser.add_argument('--train_mode', default='seg+cls+dual',
                    choices=['seg_only', 'cls_only', 'seg+cls', 'seg+dual', 'seg+cls+dual'])

# Phase-2 model/config arguments.
parser.add_argument('--n_gpu', type=int, default=1)
parser.add_argument('--deterministic', type=int, default=1)
parser.add_argument('--seed', type=int, default=1234)
parser.add_argument('--n_skip', type=int, default=3)
parser.add_argument('--vit_name', type=str, default='R50-ViT-B_16')
parser.add_argument('--vit_patches_size', type=int, default=16)
parser.add_argument('--pretrained_npz', type=str, default=vit_npz_path())
parser.add_argument('--load_imagenet_pretrain', action=argparse.BooleanOptionalAction, default=False)
parser.add_argument('--stage1_pth', type=str, default='')
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--print_interval', type=int, default=10)
parser.add_argument('--val_interval', type=int, default=1)
parser.add_argument('--save_interval', type=int, default=20)
parser.add_argument('--backup_code', action='store_true')

# Work 7: classification labels can come from heuristic methods instead of melanoma ground truth.
parser.add_argument('--cls_label_source', choices=['origin', 'heuristic', 'none', 'coarse_mask', 'fg_ratio_label'], default='heuristic')
parser.add_argument('--cls_heuristic', choices=['fg_ratio', 'bbox_ratio', 'lesion_skin_contrast', 'boundary_sharpness', 'none'], default='fg_ratio')
parser.add_argument('--cls_heuristic_threshold', type=float, default=0.1)

# Work 8: composable trainable-parameter modes.
parser.add_argument('--train_mode_params', nargs='+', default=['new_heads'],
                    choices=['new_heads', 'full', 'encoder', 'decoder', 'seg_head', 'cls_head',
                             'dual_head', 'ds_head', 'affine'])

# Work 9: CLS/patch attention interaction mode.
parser.add_argument('--cls_attention_mode', choices=['full', 'cls_reads_patches'], default='full')
args = parser.parse_args()
if 'lits' in args.data.lower():
    if args.lits_empty_weight is None:
        parser.error('--lits_empty_weight is required when --data lits')
    if args.lits_empty_weight < 0:
        parser.error('--lits_empty_weight must be >= 0')
    print('LiTS mask target: {}'.format(args.lits_mask))

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
sys.path.append('./model')
sys.path.append('./model/networks')
from model.train_phase2 import net as model
model = torch.nn.DataParallel(model)

if __name__ == '__main__':
    trainer(args, model)
