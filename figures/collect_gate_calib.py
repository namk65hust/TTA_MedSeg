"""Collect gate-calibration data for a track x arch. Per target fg-slice x descriptor:
final reliability weight w_k, teacher predicted descriptor mean, GT descriptor. Reuses the
gated-GDA build (frozen teacher, episodic) + gate. GT mask BINARIZED (labels>0) -> whole
foreground object (matches the binary output_class=2 teacher).
usage: python collect_gate_calib.py <isic|tn3k|shenzhen|crag|lits|mmwhs> [transunet|unet]"""
import os, sys, types
import numpy as np
import torch
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

os.chdir(REPO_ROOT)
sys.path.insert(0, REPO_ROOT)
from utils.paths import data_path
# do NOT front-load model/ (shadows repo utils/); train_transunet import sets it up.
from train_transunet import build_model, set_seed
from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
from networks.prep_transunet import PrepTransUNet
from networks.unet import ResNet50UNet
from networks.prep_unet import PrepUNet
from train_prep import load_checkpoint as load_prep_ckpt
from utils.global_descriptors import resolve_active, compute_gt_descriptors
from adapt.gated_gda_adapter import setup_tta as ggda_setup
from dataset import get_data

TRACK = sys.argv[1] if len(sys.argv) > 1 else 'mmwhs'
ARCH = sys.argv[2] if len(sys.argv) > 2 else 'transunet'
SCRATCH = os.environ.get('GSTU_SCRATCH', os.path.join(REPO_ROOT, 'figures', '_cache'))

# target data + is_rgb + roots (arch-independent). is_rgb True only for skin(PH2)/histology(GlaS).
TARGETS = {
    'isic':     dict(data='ph2',        is_rgb=True,  extra=dict(ph2_root=data_path('GSTransUNet/PH2/PH2Dataset'))),
    'tn3k':     dict(data='ddti',       is_rgb=False, extra=dict(ddti_root=data_path('GSTransUNet/Ultrasound/DDTI/2_preprocessed_data/stage1'))),
    'shenzhen': dict(data='montgomery', is_rgb=False, extra=dict(montgomery_root=data_path('GSTransUNet/ChestX-ray/Montgomery'))),
    'crag':     dict(data='glas',       is_rgb=True,  extra=dict(glas_root=data_path('Pathology/GlaS/Warwick_QU_Dataset'))),
    'lits':     dict(data='3d-ircadb',  is_rgb=False, extra=dict(ircad_root=data_path('GSTransUNet/3D-IRCADB'), ircad_liver_only=False, fold=None)),
    'mmwhs':    dict(data='mmwhs_ct3d', is_rgb=False, extra=dict(mmwhs_root=data_path('MMWHS/npy'), mmwhs_nii_root=data_path('MMWHS/test_nii'))),
}
PREP = {
    'transunet': {'isic': 'history/prep_isic_p1init/prep_last_50.pth', 'tn3k': 'history/prep_tn3k_p1init/prep_last_50.pth',
                  'shenzhen': 'history/prep_shenzhen_p1init/prep_last_50.pth', 'crag': 'history/prep_crag_p1init/prep_last_50.pth',
                  'lits': 'history/prep_lits_p1init/prep_last_25.pth', 'mmwhs': 'history/prep_mmwhs_mr_p1init/prep_last_50.pth'},
    'unet':      {'isic': 'history/UNET/prep_isic/prep_last_50.pth', 'tn3k': 'history/UNET/prep_tn3k/prep_last_50.pth',
                  'shenzhen': 'history/UNET/prep_shenzhen/prep_last_50.pth', 'crag': 'history/UNET/prep_crag/prep_last_50.pth',
                  'lits': 'history/UNET_PREP/lits/prep_last_25.pth', 'mmwhs': 'history/UNET_PREP/mmwhs_mr/prep_last_50.pth'},
}
AFFINE = {'transunet': ['ln', 'gn'], 'unet': ['bn']}
if TRACK not in TARGETS or ARCH not in PREP:
    raise SystemExit(f'track in {list(TARGETS)}, arch in {list(PREP)}')
tgt = TARGETS[TRACK]; prep_path = PREP[ARCH][TRACK]
SUFF = '' if ARCH == 'transunet' else f'_{ARCH}'
OUT = f'{SCRATCH}/gate_calib_{TRACK}{SUFF}.npz'

args = types.SimpleNamespace(
    vit_name='R50-ViT-B_16', vit_patches_size=16, n_skip=3, w=224, h=224,
    output_class=2, pretrained_npz='', load_imagenet_pretrain=False,
    num_workers=4, seed=1234, deterministic=1, **tgt['extra'])
set_seed(args.seed, deterministic=True)
active = resolve_active(None)
print(f'[{TRACK}/{ARCH}] active={active} target={tgt["data"]} is_rgb={tgt["is_rgb"]} prep={prep_path}', flush=True)

if ARCH == 'unet':
    base = ResNet50UNet(n_classes=2, pretrained=False).cuda()
    model = PrepUNet(base, n_classes=2, active_descriptors=active).cuda()
else:
    base = build_model(args)
    cfg = CONFIGS_ViT_seg[args.vit_name]; cfg.n_classes = 2; cfg.n_skip = args.n_skip
    cfg.patches.grid = (int(args.w/args.vit_patches_size), int(args.h/args.vit_patches_size))
    model = PrepTransUNet(base, cfg, n_classes=2, active_descriptors=active).cuda()
load_prep_ckpt(prep_path, model)
print('loaded prep ckpt', prep_path, flush=True)

gate_kwargs = dict(u_scale=2.0, i_scale=1.0, compat_min=-0.5, disagree_max=15.0, gn_min=1e-8)
adapter = ggda_setup(model, prep_ckpt_path=prep_path, active=active, n_classes=2, lr=1e-5, steps=5,
                     episodic=True, mode='full', trainable_affine_layers=AFFINE[ARCH],
                     is_rgb=tgt['is_rgb'], num_aug=4, gate_kwargs=gate_kwargs, keep_bn_stats=False, teacher_ema=None)

args.data = tgt['data']
testloader = get_data(args)['testloader']
print(f'[{TRACK}/{ARCH}] target slices:', len(testloader.dataset), flush=True)

rec = {k: {'w': [], 'tmean': [], 'gt': []} for k in active}
n_fg = 0
for batch in testloader:
    s0, _, _, mask, name = batch
    x = s0.cuda().float()
    mask = (mask.cuda() > 0).long()
    gt, valid = compute_gt_descriptors(mask, n_classes=2, active=active)
    if not bool(valid[0, 0]):
        continue
    n_fg += 1
    cache = adapter._teacher_cache(x)
    _, w = adapter._compute_gate(x, cache)
    for k in active:
        rec[k]['w'].append(float(w[k]))
        rec[k]['tmean'].append(cache[k]['mean'][0, 0].detach().cpu().numpy())
        rec[k]['gt'].append(gt[k][0, 0].detach().cpu().numpy())
    if n_fg % 50 == 0:
        print('  fg slices:', n_fg, flush=True)

print(f'[{TRACK}/{ARCH}] total fg slices:', n_fg, flush=True)
save = {'active': np.array(active)}
for k in active:
    save[f'{k}__w'] = np.array(rec[k]['w'], dtype=np.float32)
    save[f'{k}__tmean'] = np.array(rec[k]['tmean'], dtype=np.float32)
    save[f'{k}__gt'] = np.array(rec[k]['gt'], dtype=np.float32)
np.savez(OUT, **save)
print('saved', OUT, flush=True)
