"""Per-descriptor reliability-calibration figure: one line per structural descriptor (own color
+ marker), each binned into 5 quantiles by ITS OWN reliability weight; mean normalized teacher-GT
error +/- 95% bootstrap CI; per-descriptor Spearman rho in the legend. Colors = dataviz skill's
validated categorical order (blue/orange/aqua/yellow; CVD ΔE 9.1>8, contrast-WARN relieved by the
legend + distinct markers). usage: python plot_gate_calib_perdesc.py <track> [transunet|unet]"""
import os, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRACK = sys.argv[1] if len(sys.argv) > 1 else 'lits'
ARCH = sys.argv[2] if len(sys.argv) > 2 else 'unet'
SUFF = '' if ARCH == 'transunet' else f'_{ARCH}'
SCRATCH = os.environ.get('GSTU_SCRATCH', os.path.join(REPO_ROOT, 'figures', '_cache'))
NPZ = f'{SCRATCH}/gate_calib_{TRACK}{SUFF}.npz'
OUT_DIR = os.path.join(REPO_ROOT, 'figures')
rng = np.random.default_rng(0)

# dataviz categorical order (validated): slot1 blue, slot2 orange, slot3 aqua, slot4 yellow
STYLE = {
    'fg_ratio':      ('#2a78d6', 'o', 'fg-ratio'),
    'centroid':      ('#eb6834', 's', 'centroid'),
    'moments2':      ('#1baf7a', '^', '2nd moments'),
    'boundary_area': ('#eda100', 'D', 'boundary/area'),
}
d = np.load(NPZ, allow_pickle=True)
active = list(d['active'])
NB = 5
OFF = {k: o for k, o in zip(active, np.linspace(-0.13, 0.13, len(active)))}

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 12, 'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'axes.linewidth': 0.9, 'figure.dpi': 300, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, ax = plt.subplots(figsize=(5.4, 4.1))
xg = np.arange(1, NB + 1)
handles = []
for k in active:
    w = d[f'{k}__w']; tm = d[f'{k}__tmean']; gt = d[f'{k}__gt']
    s = np.maximum(gt.std(axis=0), 1e-6)
    nerr = (np.abs(tm - gt) / s).mean(axis=1)
    rho, pval = stats.spearmanr(w, nerr)
    order = np.argsort(w, kind='mergesort'); ranks = np.empty(len(w), int); ranks[order] = np.arange(len(w))
    binidx = np.minimum((ranks * NB) // len(w), NB - 1)
    means, yerr_lo, yerr_hi = [], [], []
    for b in range(NB):
        e = nerr[binidx == b]; means.append(e.mean())
        bs = stats.bootstrap((e,), np.mean, n_resamples=6000, confidence_level=0.95,
                             method='percentile', random_state=rng)
        yerr_lo.append(means[-1] - bs.confidence_interval.low); yerr_hi.append(bs.confidence_interval.high - means[-1])
    col, mk, lab = STYLE[k]
    h = ax.errorbar(xg + OFF[k], means, yerr=[yerr_lo, yerr_hi], fmt=mk + '-', color=col, ecolor=col,
                    elinewidth=1.1, capsize=2.5, capthick=1.0, markersize=6.0, markerfacecolor=col,
                    markeredgecolor='white', markeredgewidth=0.7, linewidth=1.7, zorder=3,
                    label=f'{lab}  ($\\rho$={rho:+.2f})')
    handles.append(h)
    print(f'{k:14s} rho={rho:+.3f} p={pval:.2e}', flush=True)

ax.set_xlabel('Reliability-weight quintile (low → high)')
ax.set_ylabel('Normalized teacher–GT error', labelpad=6)
ax.set_xticks(xg); ax.set_xticklabels([f'Q{i}' for i in xg])
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
ax.grid(axis='y', color='0.88', linewidth=0.7, zorder=0); ax.set_axisbelow(True)
ax.legend(loc='upper left', bbox_to_anchor=(1.015, 1.0), fontsize=10.5, frameon=True,
          framealpha=0.95, edgecolor='0.75', borderpad=0.5, labelspacing=0.4, handlelength=1.6)
fig.tight_layout()
for ext in ('pdf', 'png'):
    p = os.path.join(OUT_DIR, f'reliability_calibration_{TRACK}{SUFF}_perdesc.{ext}')
    fig.savefig(p, bbox_inches='tight', pad_inches=0.06); print('saved', p, flush=True)
