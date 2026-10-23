"""Publication-quality reliability-calibration figure for a 3D CT track.
Per (target fg-slice, descriptor): normalized teacher-vs-GT descriptor error (per-component
|teacher-gt| / per-component GT std, averaged). Pooled, binned into 5 quantiles by the final
reliability weight, mean +/- 95% bootstrap CI per bin, ordered low->high reliability.
Spearman rho/p on the raw (weight, error) pairs. usage: python plot_gate_calib.py <mmwhs|lits>"""
import os, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRACK = sys.argv[1] if len(sys.argv) > 1 else 'mmwhs'
ARCH = sys.argv[2] if len(sys.argv) > 2 else 'transunet'
SUFF = '' if ARCH == 'transunet' else f'_{ARCH}'
SCRATCH = os.environ.get('GSTU_SCRATCH', os.path.join(REPO_ROOT, 'figures', '_cache'))
NPZ = f'{SCRATCH}/gate_calib_{TRACK}{SUFF}.npz'
OUT_DIR = os.path.join(REPO_ROOT, 'figures')
os.makedirs(OUT_DIR, exist_ok=True)
rng = np.random.default_rng(0)

d = np.load(NPZ, allow_pickle=True)
active = list(d['active'])
all_w, all_err = [], []
print(f'=== {TRACK} ===')
for k in active:
    w = d[f'{k}__w']; tm = d[f'{k}__tmean']; gt = d[f'{k}__gt']
    s = np.maximum(gt.std(axis=0), 1e-6)
    nerr = (np.abs(tm - gt) / s).mean(axis=1)
    all_w.append(w); all_err.append(nerr)
    rk, pk = stats.spearmanr(w, nerr)
    print(f'  {k:14s} N={len(w)}  rho={rk:+.3f} p={pk:.2e}')
all_w = np.concatenate(all_w); all_err = np.concatenate(all_err)
rho, pval = stats.spearmanr(all_w, all_err)
print(f'pooled N={len(all_w)}  Spearman rho={rho:.4f} p={pval:.3e}', flush=True)

NB = 5
order = np.argsort(all_w, kind='mergesort')
ranks = np.empty(len(all_w), dtype=int); ranks[order] = np.arange(len(all_w))
binidx = np.minimum((ranks * NB) // len(all_w), NB - 1)
means, los, his, wmeans = [], [], [], []
for b in range(NB):
    e = all_err[binidx == b]; wmeans.append(float(all_w[binidx == b].mean())); means.append(float(e.mean()))
    bs = stats.bootstrap((e,), np.mean, n_resamples=10000, confidence_level=0.95,
                         method='percentile', random_state=rng)
    los.append(float(bs.confidence_interval.low)); his.append(float(bs.confidence_interval.high))
means = np.array(means); yerr = np.vstack([means - np.array(los), np.array(his) - means])
print('bin mean w :', [f'{x:.3f}' for x in wmeans])
print('bin mean err:', [f'{x:.3f}' for x in means], flush=True)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 12, 'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'axes.linewidth': 0.9, 'figure.dpi': 300, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, ax = plt.subplots(figsize=(4.9, 4.0))
x = np.arange(1, NB + 1); COL = '#2f6db0'
ax.errorbar(x, means, yerr=yerr, fmt='o-', color=COL, ecolor=COL, elinewidth=1.4, capsize=3.5,
            capthick=1.2, markersize=6.5, markerfacecolor=COL, markeredgecolor='white',
            markeredgewidth=0.8, linewidth=1.6, zorder=3)
ax.set_xlabel('Reliability-weight quintile (low → high)')
ax.set_ylabel('Normalized teacher–GT error', labelpad=6)
ax.set_xticks(x); ax.set_xticklabels([f'Q{i}\n$\\bar{{w}}$={wmeans[i-1]:.2f}' for i in x])
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
ax.grid(axis='y', color='0.85', linewidth=0.7, zorder=0); ax.set_axisbelow(True)
ptxt = 'p < 1e-16' if pval < 1e-16 else f'p = {pval:.1e}'
ax.text(0.96, 0.95, f'Spearman $\\rho$ = {rho:.3f}\n{ptxt}', transform=ax.transAxes, ha='right', va='top',
        fontsize=11.5, bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='0.7', linewidth=0.8))
fig.tight_layout()
for ext in ('pdf', 'png'):
    p = os.path.join(OUT_DIR, f'reliability_calibration_{TRACK}{SUFF}.{ext}')
    fig.savefig(p, bbox_inches='tight', pad_inches=0.06); print('saved', p, flush=True)
