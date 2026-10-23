"""Reliability weight vs actual adaptation utility (LiTS->IRCADb UNet) — SCATTER form.
Each point = one (volume, descriptor): x = pre-adaptation reliability weight w_k (averaged over the
volume's fg slices), y = marginal Dice gain = Dice(Base+k, ungated) - Dice(Base, no SDM). Colored by
descriptor. Overall linear trend + 95% volume-level bootstrap band; Spearman rho/p (80 pairs)."""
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
STYLE = {'fg_ratio': ('#2a78d6', 'o', 'fg-ratio'), 'centroid': ('#eb6834', 's', 'centroid'),
         'moments2': ('#1baf7a', '^', '2nd moments'), 'boundary_area': ('#eda100', 'D', 'boundary/area')}
DESCS = list(STYLE)
rng = np.random.default_rng(0)

# slice -> patient volume map (same as compute_and_log_3d_metrics)
tm = os.path.join(IRCAD, 'tumor_masks')
pats = sorted([d for d in os.listdir(tm) if os.path.isdir(os.path.join(tm, d))])
s2p = {}
for p in pats:
    for f in os.listdir(os.path.join(tm, p)):
        st = os.path.splitext(f)[0]
        if st.isdigit():
            s2p[st] = p
# per-volume mean reliability w_k over fg slices
d = np.load(f'{SCRATCH}/wk_pervol_lits_unet.npz', allow_pickle=True)
names = [str(x) for x in d['names']]
wbar = {k: {} for k in DESCS}
tmp = {k: {} for k in DESCS}
for i, nm in enumerate(names):
    p = s2p.get(nm)
    if p is None:
        continue
    for k in DESCS:
        tmp[k].setdefault(p, []).append(float(d[f'{k}__w'][i]))
for k in DESCS:
    wbar[k] = {p: float(np.mean(v)) for p, v in tmp[k].items()}

def parse_vol_dice(exp):
    dd = {}
    for line in open(os.path.join(HIST, exp, 'tta_test_log.txt')):
        m = re.search(r'vol (\S+): 3D Dice=([\d.]+)', line)
        if m:
            dd[m.group(1)] = float(m.group(2))
    return dd
base = parse_vol_dice('lits_u_util_base')
plusk = {k: parse_vol_dice(f'lits_u_util_{k}') for k in DESCS}

# assemble points
pts = {k: ([], []) for k in DESCS}   # k -> (w list, gain list)
W, G, VOL = [], [], []
for k in DESCS:
    for p in base:
        if p in plusk[k] and p in wbar[k]:
            w = wbar[k][p]; g = plusk[k][p] - base[p]
            pts[k][0].append(w); pts[k][1].append(g)
            W.append(w); G.append(g); VOL.append(p)
W = np.array(W); G = np.array(G); VOL = np.array(VOL)
rho, pval = stats.spearmanr(W, G)
print(f'pairs={len(W)}  Spearman rho={rho:.4f} p={pval:.3e}', flush=True)
for k in DESCS:
    rk, pk = stats.spearmanr(pts[k][0], pts[k][1]); print(f'  {k:14s} rho={rk:+.3f} p={pk:.2e}')

# overall linear trend + 95% volume-level bootstrap band
xg = np.linspace(W.min(), W.max(), 100)
a, b = np.polyfit(W, G, 1)
uv = sorted(set(VOL)); boot = []
for _ in range(4000):
    samp = rng.choice(uv, size=len(uv), replace=True)
    idx = np.concatenate([np.where(VOL == v)[0] for v in samp])
    if len(np.unique(W[idx])) < 2:
        continue
    aa, bb = np.polyfit(W[idx], G[idx], 1); boot.append(aa * xg + bb)
boot = np.array(boot); lo = np.percentile(boot, 2.5, axis=0); hi = np.percentile(boot, 97.5, axis=0)

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 12, 'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'axes.linewidth': 0.9, 'figure.dpi': 300, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, ax = plt.subplots(figsize=(5.6, 4.2))
ax.axhline(0.0, color='0.6', linewidth=1.0, linestyle='--', zorder=1)
ax.fill_between(xg, lo, hi, color='0.6', alpha=0.18, zorder=1, linewidth=0)
ax.plot(xg, a * xg + b, color='0.25', linewidth=1.8, zorder=4, label='linear trend')
for k in DESCS:
    col, mk, lab = STYLE[k]
    rk, _ = stats.spearmanr(pts[k][0], pts[k][1])
    ax.scatter(pts[k][0], pts[k][1], s=42, facecolor=col, edgecolor='white', linewidth=0.6,
               marker=mk, alpha=0.9, zorder=3, label=f'{lab}  ($\\rho$={rk:+.2f})')
ax.set_xlabel('Pre-adaptation reliability weight  $w_k$')
ax.set_ylabel('Marginal Dice gain  (Base+$k$ − Base)', labelpad=6)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.yaxis.set_major_locator(MaxNLocator(nbins=6)); ax.grid(color='0.9', linewidth=0.6, zorder=0)
ax.set_axisbelow(True)
ptxt = 'p < 1e-16' if pval < 1e-16 else f'p = {pval:.1e}'
ax.text(0.03, 0.03, f'Spearman $\\rho$ = {rho:.3f}\n{ptxt}   (n={len(W)})', transform=ax.transAxes,
        ha='left', va='bottom', fontsize=11, bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
        edgecolor='0.7', linewidth=0.8))
ax.legend(loc='upper left', bbox_to_anchor=(1.015, 1.0), fontsize=10, frameon=True, framealpha=0.95,
          edgecolor='0.75', labelspacing=0.4, handlelength=1.4)
fig.tight_layout()
for ext in ('pdf', 'png'):
    pth = os.path.join(OUT_DIR, f'reliability_vs_utility_lits_unet.{ext}')
    fig.savefig(pth, bbox_inches='tight', pad_inches=0.06); print('saved', pth, flush=True)
