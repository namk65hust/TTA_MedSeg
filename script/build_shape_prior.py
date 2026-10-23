"""Compute the source-domain shape-moment prior for the shape_moment adapter.
Prints two numbers: R_bar (mean class-ratio / foreground fraction) and D_bar
(mean rotation-invariant spread sqrt((mu_bar20+mu_bar02)/mu00), normalized coords),
averaged over up to N source-train masks. Usage: python build_shape_prior.py <src_key> [N]
"""
import sys, os, types
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import get_data

KEY = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400

args = types.SimpleNamespace(
    data=KEY, w=224, h=224, num_workers=4, batch_size=8, fold=None,
    isic_root='/mnt/disk1/namnp/GSTransUNet/ISIC2017',
    ph2_root='/mnt/disk1/namnp/GSTransUNet/PH2/PH2Dataset',
    tn3k_root='/mnt/disk1/namnp/GSTransUNet/Ultrasound/TN3K/tn3k',
    crag_root='/mnt/disk1/namnp/Pathology/CRAG',
    glas_root='/mnt/disk1/namnp/Pathology/GlaS/Warwick_QU_Dataset',
    lits_root='/mnt/disk1/namnp/GSTransUNet/LITS',
    ircad_root='/mnt/disk1/namnp/GSTransUNet/3D-IRCADB',
    shenzhen_root='/mnt/disk1/namnp/GSTransUNet/ChestX-ray/Shenzhen',
    montgomery_root='/mnt/disk1/namnp/GSTransUNet/ChestX-ray/Montgomery',
    lits_empty_frac=0.2, lits_val_mod=10, lits_mask='liver', sz_val_mod=10, ircad_liver_only=True,
)
loader = get_data(args)['trainloader']

H = W = 224
u = np.linspace(0, 1, W)[None, :]
v = np.linspace(0, 1, H)[:, None]
Rs, Ds, seen = [], [], 0
for batch in loader:
    masks = batch[1].numpy()                       # (B, H, W) in {0,1}
    for m in masks:
        b = (m > 0).astype(np.float64)
        Rs.append(b.mean())
        A = b.sum()
        if A > 0:
            cu = (b * u).sum() / A
            cv = (b * v).sum() / A
            mu20 = (b * (u - cu) ** 2).sum()
            mu02 = (b * (v - cv) ** 2).sum()
            Ds.append(np.sqrt((mu20 + mu02) / A))
        seen += 1
    if seen >= N:
        break

R_bar = float(np.mean(Rs))
D_bar = float(np.mean(Ds)) if Ds else 0.2
print(f"{R_bar:.6f} {D_bar:.6f}")
