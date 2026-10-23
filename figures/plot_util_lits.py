"""Reliability weight vs actual adaptation utility, LiTS->IRCADb UNet.
Marginal Dice gain per (volume, descriptor) = Dice(Base+descriptor, ungated) - Dice(Base, no SDM),
from per-volume 3D Dice. Reliability = pre-adaptation gate w_k averaged over the volume's fg slices.
80 (volume,descriptor) pairs -> 5 quintiles by reliability; mean marginal gain +/- 95% VOLUME-level
bootstrap CI; Spearman(reliability, gain). Publication style; PDF + 300-dpi PNG."""
import os, re, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from utils.paths import data_path

SCRATCH = os.environ.get('GSTU_SCRATCH', os.path.join(REPO_ROOT, 'figures', '_cache'))
HIST = os.path.join(REPO_ROOT, 'history', '3D')
IRCAD = data_path('GSTransUNet/3D-IRCADB')
OUT_DIR = os.path.join(REPO_ROOT, 'figures')
DESCS = ['fg_ratio', 'centroid', 'moments2', 'boundary_area']
rng = np.random.default_rng(0)

# --- slice name -> patient volume map (same grouping as compute_and_log_3d_metrics) ---
tm = os.path.join(IRCAD, 'tumor_masks')
patients = sorted([d for d in os.listdir(tm) if os.path.isdir(os.path.join(tm, d))])
slice2pat = {}
for p in patients:
    for f in os.listdir(os.path.join(tm, p)):
        stem = os.path.splitext(f)[0]
        if stem.isdigit():
            slice2pat[stem] = p

# --- per-volume mean reliability w_k over fg slices ---
d = np.load(f'{SCRATCH}/wk_pervol_lits_unet.npz', allow_pickle=True)
names = [str(x) for x in d['names']]
wk_vol = {k: {} for k in DESCS}   # descriptor -> {patient: [w...]}
for i, nm in enumerate(names):
    p = slice2pat.get(nm)
    if p is None:
        continue
    for k in DESCS:
        wk_vol[k].setdefault(p, []).append(float(d[f'{k}__w'][i]))
wbar = {k: {p: float(np.mean(v)) for p, v in wk_vol[k].items()} for k in DESCS}

# --- parse per-volume 3D Dice from each config log ---
def parse_vol_dice(exp):
    f = os.path.join(HIST, exp, 'tta_test_log.txt')
    dice = {}
    for line in open(f):
        m = re.search(r'vol (\S+): 3D Dice=([\d.]+)', line)
        if m:
            dice[m.group(1)] = float(m.group(2))
    return dice
base = parse_vol_dice('lits_u_util_base')
plusk = {k: parse_vol_dice(f'lits_u_util_{k}') for k in DESCS}

# --- assemble (volume, descriptor) pairs ---
W, GAIN, VOL = [], [], []
for k in DESCS:
    for p in base:
        if p in plusk[k] and p in wbar[k]:
            W.append(wbar[k][p]); GAIN.append(plusk[k][p] - base[p]); VOL.append(p)
W = np.array(W); GAIN = np.array(GAIN); VOL = np.array(VOL)
print(f'pairs={len(W)} (vols={len(set(VOL))} x descs={len(DESCS)})', flush=True)
rho, pval = stats.spearmanr(W, GAIN)
print(f'Spearman rho={rho:.4f} p={pval:.3e}', flush=True)

# --- 5 quantile bins by reliability; per-bin mean + 95% VOLUME-level bootstrap CI ---
NB = 5
order = np.argsort(W, kind='mergesort'); ranks = np.empty(len(W), int); ranks[order] = np.arange(len(W))
binidx = np.minimum((ranks * NB) // len(W), NB - 1)
uniq_vols = sorted(set(VOL))
means, los, his, wmeans = [], [], [], []
for b in range(NB):
    sel = binidx == b
    means.append(float(GAIN[sel].mean())); wmeans.append(float(W[sel].mean()))
    boot = []
    for _ in range(10000):
        samp = rng.choice(uniq_vols, size=len(uniq_vols), replace=True)
        vals = np.array([g for v in samp for g in GAIN[sel & (VOL == v)]])
        if len(vals):
            boot.append(vals.mean())
    boot = np.array(boot)
    los.append(float(np.percentile(boot, 2.5))); his.append(float(np.percentile(boot, 97.5)))
means = np.array(means); yerr = np.vstack([means - np.array(los), np.array(his) - means])
print('bin mean w   :', [f'{x:.3f}' for x in wmeans])
print('bin mean gain:', [f'{x:+.4f}' for x in means], flush=True)

# --- plot ---
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 12, 'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'axes.linewidth': 0.9, 'figure.dpi': 300, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, ax = plt.subplots(figsize=(5.0, 4.0)); x = np.arange(1, NB + 1); COL = '#2f6db0'
ax.axhline(0.0, color='0.6', linewidth=1.0, linestyle='--', zorder=1)
ax.errorbar(x, means, yerr=yerr, fmt='o-', color=COL, ecolor=COL, elinewidth=1.4, capsize=3.5,
            capthick=1.2, markersize=6.5, markerfacecolor=COL, markeredgecolor='white',
            markeredgewidth=0.8, linewidth=1.6, zorder=3)
ax.set_xlabel('Reliability-weight quintile (low → high)')
ax.set_ylabel('Marginal Dice gain  (Base+$k$ − Base)', labelpad=6)
ax.set_xticks(x); ax.set_xticklabels([f'Q{i}\n$\\bar{{w}}$={wmeans[i-1]:.2f}' for i in x])
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.yaxis.set_major_locator(MaxNLocator(nbins=6)); ax.grid(axis='y', color='0.88', linewidth=0.7, zorder=0)
ax.set_axisbelow(True)
ptxt = 'p < 1e-16' if pval < 1e-16 else f'p = {pval:.1e}'
ax.text(0.04, 0.96, f'Spearman $\\rho$ = {rho:.3f}\n{ptxt}', transform=ax.transAxes, ha='left', va='top',
        fontsize=11.5, bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='0.7', linewidth=0.8))
fig.tight_layout()
for ext in ('pdf', 'png'):
    p = os.path.join(OUT_DIR, f'reliability_vs_utility_lits_unet.{ext}')
    fig.savefig(p, bbox_inches='tight', pad_inches=0.06); print('saved', p, flush=True)
