"""Basic tests for gated_global_descriptor_adaptor.

Run:  CUDA_VISIBLE_DEVICES=0 python adapt/test_gated_gda.py [prep_ckpt.pth]

Covers: frozen-teacher behavior, descriptor-wise gating, no-update decisions,
episodic reset, and label-free adaptation. Uses a prepared checkpoint (default
history/prep_isic_p1init/prep_last_50.pth) and random target images (no labels).
"""
import os
import sys
import types

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
for rel in ('model', 'model/networks'):
    sys.path.append(os.path.join(ROOT, rel))
os.chdir(ROOT)

import torch

from adapt.descriptor_gate import HeuristicGate, build_gate
from adapt.gated_gda_adapter import setup_tta
from train_transunet import build_model
from train_prep import load_checkpoint as load_prep
from networks.vit_seg_modeling import CONFIGS as CFG
from networks.prep_transunet import PrepTransUNet

PREP = sys.argv[1] if len(sys.argv) > 1 else 'history/prep_isic_p1init/prep_last_50.pth'
_PASS, _FAIL = [], []


def check(name, cond, detail=''):
    (_PASS if cond else _FAIL).append(name)
    print(('  PASS ' if cond else '  FAIL ') + name + (f'  [{detail}]' if detail else ''))


# ---------------- pure gate test (no model) ----------------
def test_heuristic_gate():
    print('\n[test] descriptor-wise gating (HeuristicGate)')
    g = HeuristicGate()
    good = {'k': dict(uncertainty=0.05, instability=0.02, disagreement=1.0, grad_norm=1.0, grad_compat=0.9)}
    opp = {'k': dict(uncertainty=0.05, instability=0.02, disagreement=1.0, grad_norm=1.0, grad_compat=-0.9)}
    zero = {'k': dict(uncertainty=0.05, instability=0.02, disagreement=1.0, grad_norm=0.0, grad_compat=0.9)}
    wild = {'k': dict(uncertainty=0.05, instability=0.02, disagreement=999.0, grad_norm=1.0, grad_compat=0.9)}
    wg, wo, wz, ww = g(good)['k'], g(opp)['k'], g(zero)['k'], g(wild)['k']
    check('reliable descriptor -> high w', wg > 0.6, f'w={wg:.3f}')
    check('gradient opposing trusted loss -> disabled', wo == 0.0, f'w={wo:.3f}')
    check('uninformative (grad_norm 0) -> disabled', wz == 0.0, f'w={wz:.3f}')
    check('extreme disagreement -> disabled', ww == 0.0, f'w={ww:.3f}')
    check('build_gate falls back to heuristic (no gate in prep ckpt)',
          build_gate(PREP)[1] == 'heuristic')


# ---------------- model-based tests ----------------
def _fresh_model():
    args = types.SimpleNamespace(vit_name='R50-ViT-B_16', output_class=2, n_skip=3, w=224, h=224,
                                 vit_patches_size=16, load_imagenet_pretrain=False, pretrained_npz='')
    base = build_model(args)
    cfg = CFG['R50-ViT-B_16']; cfg.n_classes = 2; cfg.n_skip = 3; cfg.patches.grid = (14, 14)
    model = PrepTransUNet(base, cfg, n_classes=2).cuda()
    load_prep(PREP, model)
    return model


def _drift(tta):
    return float(torch.sqrt(sum(((p - q) ** 2).sum()
                for p, q in zip(tta.params, tta.src_params)) + 1e-12))


def run_model_tests():
    torch.manual_seed(0)
    x = torch.randn(6, 3, 224, 224).cuda()

    # frozen teacher + student updates (full mode)
    print('\n[test] frozen-teacher behavior + student update (full mode)')
    tta = setup_tta(_fresh_model(), prep_ckpt_path=PREP, mode='full', trainable_affine_layers=['ln', 'gn'],
                    steps=3, gate_skip_thresh=0.0)  # skip disabled so it adapts
    tsnap = [p.detach().clone() for p in tta.teacher.parameters()]
    tta.eval()
    with torch.no_grad():
        out = tta(x)
    teacher_changed = max(float((a - b).abs().max()) for a, b in zip(tta.teacher.parameters(), tsnap))
    check('output shape (6,2,224,224)', tuple(out.shape) == (6, 2, 224, 224))
    check('teacher params UNCHANGED after adaptation', teacher_changed == 0.0, f'max|Δ|={teacher_changed:.2e}')
    check('student params moved (adaptation happened)', _drift(tta) > 0, f'drift={_drift(tta):.4f}')
    check('GDM heads frozen (0 trainable under gdm)',
          sum(p.requires_grad for n, p in tta.student.named_parameters() if n.startswith('gdm')) == 0)

    # descriptor-wise gating populated
    print('\n[test] descriptor-wise gating populated per descriptor')
    check('gate weights logged for all active descriptors',
          all(tta.sig[k]['w'] >= 0 for k in tta.active) and tta.sig_n > 0)

    # no-update decision (impossible reliability threshold -> skip)
    print('\n[test] no-update decision (aggregated reliability below threshold)')
    tta_skip = setup_tta(_fresh_model(), prep_ckpt_path=PREP, mode='full', trainable_affine_layers=['ln', 'gn'],
                         steps=3, gate_skip_thresh=2.0)  # mean w_k in [0,1] < 2.0 always -> skip
    tta_skip.eval()
    with torch.no_grad():
        tta_skip(x)
    check('adaptation skipped when reliability < threshold', tta_skip.stats['skipped'] == 1)
    check('no updates on skip', tta_skip.stats['updates'] == 0)
    check('no param drift on skip', _drift(tta_skip) < 1e-5, f'drift={_drift(tta_skip):.2e}')

    # episodic reset restores source weights
    print('\n[test] episodic reset restores source weights')
    tta_ep = setup_tta(_fresh_model(), prep_ckpt_path=PREP, mode='full', trainable_affine_layers=['ln', 'gn'],
                       steps=3, episodic=True, gate_skip_thresh=0.0)
    tta_ep.eval()
    with torch.no_grad():
        tta_ep(x)
    drift_after = _drift(tta_ep)
    tta_ep.reset()
    drift_reset = _drift(tta_ep)
    check('student drifted during adaptation', drift_after > 0, f'{drift_after:.4f}')
    check('reset() restores source weights (drift ~0)', drift_reset < 1e-5, f'{drift_reset:.2e}')

    # source_only never updates
    print('\n[test] source_only mode leaves student unchanged')
    tta_src = setup_tta(_fresh_model(), prep_ckpt_path=PREP, mode='source_only', trainable_affine_layers=['ln', 'gn'])
    tta_src.eval()
    with torch.no_grad():
        tta_src(x)
    check('source_only: 0 updates', tta_src.stats['updates'] == 0)
    check('source_only: no drift', _drift(tta_src) < 1e-6)

    # label-free: forward takes only the image, no labels anywhere
    print('\n[test] label-free adaptation (forward signature takes only image)')
    import inspect
    sig = inspect.signature(tta.forward)
    check('forward(x) has no label argument', list(sig.parameters.keys()) == ['x'])


if __name__ == '__main__':
    if not os.path.exists(PREP):
        print(f'prep checkpoint not found: {PREP} (pass one as argv[1])')
        sys.exit(2)
    test_heuristic_gate()
    run_model_tests()
    print('\n==== {} passed, {} failed ===='.format(len(_PASS), len(_FAIL)))
    if _FAIL:
        print('FAILED:', _FAIL)
        sys.exit(1)
    print('ALL TESTS PASSED')
