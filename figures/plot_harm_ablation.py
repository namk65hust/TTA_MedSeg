"""Harmful-adaptation ablation (TransUNet), per-volume. g_i = Dice_adapted - Dice_prepared per target
volume, for uniform SDM / reliability-weighted SDM / full proposal, on MRI->CT (n=4) and LiTS->IRCADb
(n=20). Reports mean gain, NAR = mean[g<-0.005], win/tie/loss (+/-0.001), and a paired per-volume gain
plot with a zero line + 95% volume-level bootstrap CIs."""
import os, re
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HIST = os.path.join(REPO_ROOT, 'history', '3D')
OUT_DIR = os.path.join(REPO_ROOT, 'figures')
rng = np.random.default_rng(0)
CFGS = [('ungated_global', 'uniform\nSDM', '#eb6834'),
        ('gated_global', 'reliability-\nweighted SDM', '#2a78d6'),
        ('full', 'full\nproposal', '#1baf7a')]
TRACKS = [('mmwhs', 'MRI→CT  (n=4)'), ('lits', 'LiTS→IRCADb  (n=20)')]

def parse_vol_dice(exp):
    f = os.path.join(HIST, exp, 'tta_test_log.txt')
    dd = {}
    for line in open(f):
        m = re.search(r'vol (\S+): 3D Dice=([\d.]+)', line)
        if m:
            dd[m.group(1)] = float(m.group(2))
    return dd

def boot_ci(vals, n=10000):
    vals = np.asarray(vals)
    bs = [rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n)]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)

print(f"{'track':7s} {'config':22s} {'meanΔ':>8s} {'NAR':>6s} {'win':>6s} {'tie':>6s} {'loss':>6s}  n")
rows = {}
for tk, _ in TRACKS:
    base = parse_vol_dice(f'harm_{tk}_source_only')
    rows[tk] = {}
    for cfg, _, _ in CFGS:
        adapt = parse_vol_dice(f'harm_{tk}_{cfg}')
        vols = sorted(set(base) & set(adapt))
        g = np.array([adapt[v] - base[v] for v in vols])
        rows[tk][cfg] = (vols, g)
        nar = float(np.mean(g < -0.005)); win = float(np.mean(g > 0.001))
        tie = float(np.mean(np.abs(g) <= 0.001)); loss = float(np.mean(g < -0.001))
        print(f"{tk:7s} {cfg:22s} {g.mean():+8.4f} {nar:6.2f} {win:6.2f} {tie:6.2f} {loss:6.2f}  {len(g)}")

# --- paired per-volume gain plot (2 panels) ---
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 12, 'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'axes.linewidth': 0.9, 'figure.dpi': 300, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3))
for ax, (tk, title) in zip(axes, TRACKS):
    xs = np.arange(1, len(CFGS) + 1)
    # paired lines: one per volume across the 3 configs
    vols0 = rows[tk][CFGS[0][0]][0]
    M = np.vstack([rows[tk][c[0]][1] for c in CFGS])   # (3, nvol)
    for j in range(M.shape[1]):
        ax.plot(xs, M[:, j], '-', color='0.7', linewidth=0.7, alpha=0.6, zorder=1)
    ax.axhline(0.0, color='0.4', linewidth=1.0, linestyle='--', zorder=2)
    for i, (cfg, lab, col) in enumerate(CFGS):
        g = rows[tk][cfg][1]
        jit = (rng.random(len(g)) - 0.5) * 0.12
        ax.scatter(np.full(len(g), xs[i]) + jit, g, s=34, facecolor=col, edgecolor='white',
                   linewidth=0.5, alpha=0.85, zorder=3)
        lo, hi = boot_ci(g)
        ax.errorbar(xs[i] + 0.24, g.mean(), yerr=[[g.mean() - lo], [hi - g.mean()]], fmt='D',
                    color=col, ecolor=col, elinewidth=1.6, capsize=4, capthick=1.4, markersize=7,
                    markeredgecolor='0.2', markeredgewidth=0.7, zorder=4)
    ax.set_xticks(xs); ax.set_xticklabels([c[1] for c in CFGS])
    ax.set_xlim(0.5, len(CFGS) + 0.6)
    ax.set_title(title, fontsize=12.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(axis='y', color='0.9', linewidth=0.6, zorder=0); ax.set_axisbelow(True)
axes[0].set_ylabel('Per-volume Dice gain  $g_i$ = adapted − prepared', labelpad=6)
fig.tight_layout()
for ext in ('pdf', 'png'):
    p = os.path.join(OUT_DIR, f'harmful_adaptation_transunet.{ext}')
    fig.savefig(p, bbox_inches='tight', pad_inches=0.06); print('saved', p, flush=True)
