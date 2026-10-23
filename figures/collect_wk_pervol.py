"""Per-slice pre-adaptation reliability weight w_k (full gated gate, all descriptors) for
LiTS->IRCADb on UNet, with the slice name so Part C can group into patient volumes (via
tumor_masks/) and average w_k over each volume's foreground slices."""
import os, sys, types
import numpy as np
import torch
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO_ROOT); sys.path.insert(0, REPO_ROOT)
from utils.paths import data_path
from train_transunet import set_seed
from networks.unet import ResNet50UNet
from networks.prep_unet import PrepUNet
from train_prep import load_checkpoint as load_prep_ckpt
from utils.global_descriptors import resolve_active, compute_gt_descriptors
from adapt.gated_gda_adapter import setup_tta as ggda_setup
from dataset import get_data

SCRATCH = os.environ.get('GSTU_SCRATCH', os.path.join(REPO_ROOT, 'figures', '_cache'))
PREP = 'history/UNET_PREP/lits/prep_last_25.pth'
args = types.SimpleNamespace(w=224, h=224, output_class=2, num_workers=4, seed=1234, deterministic=1,
                             data='3d-ircadb', ircad_root=data_path('GSTransUNet/3D-IRCADB'),
                             ircad_liver_only=False, fold=None)
set_seed(args.seed, deterministic=True)
active = resolve_active(None)
base = ResNet50UNet(n_classes=2, pretrained=False).cuda()
model = PrepUNet(base, n_classes=2, active_descriptors=active).cuda()
load_prep_ckpt(PREP, model)
gate_kwargs = dict(u_scale=2.0, i_scale=1.0, compat_min=-0.5, disagree_max=15.0, gn_min=1e-8)
adapter = ggda_setup(model, prep_ckpt_path=PREP, active=active, n_classes=2, lr=1e-5, steps=5,
                     episodic=True, mode='full', trainable_affine_layers=['bn'], is_rgb=False,
                     num_aug=4, gate_kwargs=gate_kwargs, keep_bn_stats=False, teacher_ema=None)
testloader = get_data(args)['testloader']
print('slices:', len(testloader.dataset), flush=True)
names = []; W = {k: [] for k in active}
n = 0
for batch in testloader:
    s0, _, _, mask, name = batch
    x = s0.cuda().float(); m = (mask.cuda() > 0).long()
    _, valid = compute_gt_descriptors(m, n_classes=2, active=active)
    if not bool(valid[0, 0]):
        continue
    n += 1
    cache = adapter._teacher_cache(x)
    _, w = adapter._compute_gate(x, cache)
    names.append(str(name[0]) if isinstance(name, (list, tuple)) else str(name))
    for k in active:
        W[k].append(float(w[k]))
    if n % 100 == 0:
        print('  fg slices:', n, flush=True)
print('total fg slices:', n, flush=True)
out = {'active': np.array(active), 'names': np.array(names)}
for k in active:
    out[f'{k}__w'] = np.array(W[k], dtype=np.float32)
np.savez(f'{SCRATCH}/wk_pervol_lits_unet.npz', **out)
print('saved', f'{SCRATCH}/wk_pervol_lits_unet.npz', flush=True)
