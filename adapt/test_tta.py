import argparse
import logging
import os
import sys

import numpy as np
import torch

# Add paths so we can import model and utils from the Exp-TransUNet root.
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
for rel_path in ('model', os.path.join('model', 'networks')):
    abs_path = os.path.join(ROOT_DIR, rel_path)
    if abs_path not in sys.path:
        sys.path.append(abs_path)

from dataset import get_data
from utils.paths import data_path, vit_npz_path
from utils.runtime import get_cls_label
from utils.validate import val_mode_seg_multi_scale, val_mode_seg_multi_scale_transunet


def get_adapter_setup(adapter_name):
    adapter_name = adapter_name.lower()
    if adapter_name == 'tent':
        from adapt.adapter import setup_tta
    elif adapter_name == 'eata':
        from adapt.eata_adapter import setup_tta
    elif adapter_name == 'sar':
        from adapt.sar_adapter import setup_tta
    elif adapter_name == 'cotta':
        from adapt.cotta_adapter import setup_tta
    elif adapter_name == 'shape_moment':
        from adapt.shape_moment_adapter import setup_tta
    else:
        raise ValueError(f'Unsupported adapter style: {adapter_name}')
    return setup_tta


def _build_phase1_seg_model(args):
    """Build the plain phase-1 segmentation model per --arch (returns a cuda model
    whose forward yields seg logits, either a tensor or a tuple whose [0] is it)."""
    if getattr(args, 'arch', 'transunet') == 'unet':
        from networks.unet import ResNet50UNet
        return ResNet50UNet(n_classes=args.output_class, pretrained=False).cuda()
    from train_transunet import build_model
    return build_model(args)


def run_phase1_original_tta_test(args, kind):
    """tent/sar/cotta in their ORIGINAL (non-MT) form on the phase-1 plain seg model,
    for either --arch transunet or --arch unet. Adapts norm affine params only and
    evaluates with the 3-scale/flip-rot protocol (val_mode_seg_multi_scale_transunet)."""
    from train_transunet import set_seed

    os.makedirs(os.path.join('./history', args.exp_name), exist_ok=True)
    log_file = os.path.join('./history', args.exp_name, 'tta_test_log.txt')
    logging.basicConfig(filename=log_file, level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('Start PHASE-1 {} TTA (original version, arch={}).'.format(kind.upper(), getattr(args, 'arch', 'transunet')))
    if args.pretrain == '':
        raise ValueError('You must specify --pretrain or --checkpoint for the phase-1 {} baseline'.format(kind))

    set_seed(args.seed, deterministic=bool(args.deterministic))
    testloader = get_data(args)['testloader']
    logging.info('Test samples: {}'.format(len(testloader.dataset)))

    model = _build_phase1_seg_model(args)
    logging.info(f'Loading phase-1 checkpoint from {args.pretrain}')
    load_checkpoint(model, args.pretrain)
    logging.info('Load Phase-1 Model Finish!')

    affine_layers = parse_affine_layers_arg(args.trainable_affine_layers)
    logging.info('{}_phase1 trainable affine: {}'.format(kind, affine_layers if affine_layers is not None else 'all'))
    if kind == 'tent':
        from adapt.tent_phase1_adapter import setup_tta
        tta_model = setup_tta(model, lr=args.tta_lr, steps=args.tta_steps, episodic=True,
                              trainable_affine_layers=affine_layers, keep_bn_stats=args.gda_keep_bn_stats)
        title = 'PHASE-1 TENT Results:'
    elif kind == 'sar':
        from adapt.sar_phase1_adapter import setup_tta
        tta_model = setup_tta(model, lr=args.tta_lr, steps=args.tta_steps, episodic=True,
                              trainable_affine_layers=affine_layers, keep_bn_stats=args.gda_keep_bn_stats,
                              e_margin=args.sar_e_margin)
        title = 'PHASE-1 SAR Results:'
    elif kind == 'eata':
        from adapt.eata_phase1_adapter import setup_tta
        tta_model = setup_tta(model, lr=args.tta_lr, steps=args.tta_steps, episodic=True,
                              trainable_affine_layers=affine_layers, keep_bn_stats=args.gda_keep_bn_stats,
                              e_margin=args.eata_e_margin, d_margin=args.eata_d_margin)
        title = 'PHASE-1 EATA Results:'
    elif kind == 'cotta':
        from adapt.cotta_phase1_adapter import setup_tta
        tta_model = setup_tta(model, lr=args.tta_lr, steps=args.tta_steps, episodic=True,
                              trainable_affine_layers=affine_layers, keep_bn_stats=args.gda_keep_bn_stats,
                              mt_alpha=args.cotta_mt_alpha, rst_m=args.cotta_rst, ap=args.cotta_ap,
                              num_aug=args.cotta_num_aug, image_size=args.w)
        title = 'PHASE-1 COTTA Results:'
    elif kind == 'grata':
        from adapt.grata_phase1_adapter import setup_tta
        tta_model = setup_tta(model, lr=args.tta_lr, steps=args.tta_steps, episodic=True,
                              trainable_affine_layers=affine_layers, keep_bn_stats=args.gda_keep_bn_stats)
        title = 'PHASE-1 GRATA Results:'
    else:
        raise ValueError('unknown original-TTA kind {}'.format(kind))
    summarize_tta_params(tta_model, logging)

    preds3d = {} if getattr(args, 'eval_3d', False) else None
    metrics = val_mode_seg_multi_scale_transunet(
        args, testloader, tta_model, './history/' + args.exp_name,
        visualize=not args.no_visualize, collect_preds=preds3d,
    )
    log_results(title, metrics, logging)
    if preds3d is not None:
        compute_and_log_3d_metrics(preds3d, args, logging, 'PHASE1-' + kind.upper())
    logging.info('Testing process completed.')


def run_phase1_detta_test(args):
    """DeTTA baseline: denoising test-time adaptation on the phase-1 DeY-TransUNet.

    `--pretrain`/`--checkpoint` must point to a DeY-Net checkpoint produced by
    train_deynet.py (a full DeYTransUNet state_dict with the denoising decoder)."""
    from train_transunet import build_model, set_seed
    from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
    from networks.deynet import DeYTransUNet
    from adapt.detta_phase1_adapter import setup_tta as detta_setup

    os.makedirs(os.path.join('./history', args.exp_name), exist_ok=True)
    log_file = os.path.join('./history', args.exp_name, 'tta_test_log.txt')
    logging.basicConfig(filename=log_file, level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('Start PHASE-1 DeTTA (denoising test-time adaptation).')
    if args.pretrain == '':
        raise ValueError('You must specify --pretrain/--checkpoint pointing to a DeY-Net checkpoint (train_deynet.py)')

    set_seed(args.seed, deterministic=bool(args.deterministic))
    testloader = get_data(args)['testloader']
    logging.info('Test samples: {}'.format(len(testloader.dataset)))

    if getattr(args, 'arch', 'transunet') == 'unet':
        from networks.unet import ResNet50UNet
        from networks.deynet_unet import DeYUNet
        base = ResNet50UNet(n_classes=args.output_class, pretrained=False).cuda()
        model = DeYUNet(base, recon_channels=3).cuda()
    else:
        base = build_model(args)
        config_vit = CONFIGS_ViT_seg[args.vit_name]
        config_vit.n_classes = args.output_class
        config_vit.n_skip = args.n_skip
        if args.vit_name.find('R50') != -1:
            config_vit.patches.grid = (int(args.w / args.vit_patches_size), int(args.h / args.vit_patches_size))
        model = DeYTransUNet(base, config_vit, recon_channels=3).cuda()

    logging.info(f'Loading DeY-Net checkpoint from {args.pretrain}')
    load_checkpoint(model, args.pretrain)
    logging.info('Load DeY-Net Model Finish!')

    affine_layers = parse_affine_layers_arg(args.trainable_affine_layers)
    logging.info('detta_phase1 trainable affine: {}'.format(affine_layers if affine_layers is not None else 'all'))
    tta_model = detta_setup(model, lr=args.tta_lr, steps=args.tta_steps, episodic=True,
                            trainable_affine_layers=affine_layers)
    summarize_tta_params(tta_model, logging)

    preds3d = {} if getattr(args, 'eval_3d', False) else None
    metrics = val_mode_seg_multi_scale_transunet(
        args, testloader, tta_model, './history/' + args.exp_name,
        visualize=not args.no_visualize, collect_preds=preds3d,
    )
    log_results('PHASE-1 DeTTA Results:', metrics, logging)
    if preds3d is not None:
        compute_and_log_3d_metrics(preds3d, args, logging, 'PHASE1-DeTTA')
    logging.info('Testing process completed.')


def parse_affine_layers_arg(raw_values):
    if raw_values is None:
        return ['bn', 'ln', 'gn']
    items = []
    for raw in raw_values:
        for piece in str(raw).split(','):
            token = piece.strip().lower()
            if token:
                items.append(token)
    if any(x in ['all', 'full'] for x in items):
        return None
    dedup = []
    for item in items:
        if item not in dedup:
            dedup.append(item)
    return dedup


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        checkpoint = checkpoint['state_dict']

    try:
        model.load_state_dict(checkpoint)
        return
    except RuntimeError:
        pass

    target_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    model_state = target_model.state_dict()
    filtered = {}
    for key, value in checkpoint.items():
        clean_key = key[7:] if key.startswith('module.') else key
        if clean_key in model_state and tuple(model_state[clean_key].shape) == tuple(value.shape):
            filtered[clean_key] = value
    missing, unexpected = target_model.load_state_dict(filtered, strict=False)
    logging.info('Loaded tensors: {}'.format(len(filtered)))
    if missing:
        logging.info('Missing tensors after checkpoint load: {}'.format(', '.join(list(missing)[:20])))
    if unexpected:
        logging.info('Unexpected tensors after checkpoint load: {}'.format(', '.join(list(unexpected)[:20])))


def summarize_tta_params(tta_model, logger):
    trainable = []
    frozen = 0
    total = 0
    base = tta_model.model if hasattr(tta_model, 'model') else tta_model
    for name, param in base.named_parameters():
        numel = param.numel()
        total += numel
        if param.requires_grad:
            trainable.append((name, numel))
        else:
            frozen += numel

    trainable_numel = sum(numel for _, numel in trainable)
    logger.info(f'TTA params -> total: {total:,} | trainable: {trainable_numel:,} | frozen: {frozen:,}')
    logger.info(f'TTA trainable tensors: {len(trainable)}')
    if trainable:
        logger.info('First trainable params: {}'.format(', '.join(name for name, _ in trainable[:20])))


def log_tta_loss_config(args, logger):
    logger.info('TTA loss configuration:')
    for name, lam in [
        ('mask_entropy', args.lambda_mask),
        ('cls_entropy', args.lambda_cls),
        ('att_entropy', args.lambda_att),
        ('correlation', args.lambda_corr),
        ('dual_consistency', args.lambda_dual),
    ]:
        status = 'ENABLED' if lam != 0 else 'DISABLED'
        logger.info(f'  - {name}: lambda={lam} ({status})')


def log_results(prefix, metrics, logger):
    vacc, vdice, vsen, vspe, vjac_score, total_acc, m_acc, s_acc, dic = metrics
    logger.info(prefix)
    logger.info(
        'SEGMENTATION -> TACC: {:.4f}, TDICE: {:.4f}, TSEN: {:.4f}, TSPE: {:.4f}, TJAC: {:.4f}'.format(
            np.nanmean(vacc), np.nanmean(vdice), np.nanmean(vsen), np.nanmean(vspe), np.nanmean(vjac_score)
        )
    )
    logger.info('CLASSIFICATION -> Total acc: {:.4f}, Class-1 recall: {:.4f}'.format(total_acc, m_acc))


def compute_and_log_3d_metrics(collect_preds, args, logger, tag):
    """Stack per-slice binary predictions into per-patient 3D volumes (3D-IRCADb)
    and report volumetric 3D Dice + HD95. Patient membership and z-order come from
    tumor_masks/<patient>/, which lists that patient's global slice indices in order.
    HD95 is in pixels at the eval resolution (isotropic; no DICOM spacing available)."""
    import numpy as np
    from medpy.metric.binary import hd95 as _hd95

    def _vol_metrics(groups):
        """groups: list of (vol_name, [collect_preds keys in z-order]) -> log 3D Dice + HD95."""
        dices, hds, per, empty_pred = [], [], [], 0
        for name, keys in groups:
            pv, gv = [], []
            for k in keys:
                pr, gt = collect_preds[k]
                pv.append(pr); gv.append(gt)
            if not pv:
                continue
            pv = np.stack(pv, 0).astype(np.uint8)
            gv = np.stack(gv, 0).astype(np.uint8)
            inter = int((pv & gv).sum()); denom = int(pv.sum() + gv.sum())
            d = (2.0 * inter / denom) if denom > 0 else 1.0
            dices.append(d)
            if pv.sum() == 0 or gv.sum() == 0:
                empty_pred += int(pv.sum() == 0); h = float('nan')
            else:
                h = float(_hd95(pv, gv))
            hds.append(h); per.append((name, d, h, pv.shape[0]))
        md = float(np.nanmean(dices)) if dices else float('nan')
        valid_h = [x for x in hds if not np.isnan(x)]
        mh = float(np.mean(valid_h)) if valid_h else float('nan')
        logger.info('================ 3D VOLUMETRIC ({}) ================'.format(tag))
        for name, d, h, n in per:
            logger.info('   vol {}: 3D Dice={:.4f}  HD95={:.2f}px  ({} slices)'.format(name, d, h, n))
        logger.info('{} -> 3D Dice (mean over {} vols)={:.4f} | HD95 (mean, px@{}, isotropic)={:.2f} | empty-pred vols={}'.format(
            tag, len(dices), md, args.w, mh, empty_pred))
        return md, mh

    # --- MM-WHS: group by slice-name "<vol>_z<zzz>" (no tumor_masks structure) ---
    if 'mmwhs' in getattr(args, 'data', '').lower():
        import re
        import collections
        vols = collections.defaultdict(list)
        for key in collect_preds:
            m = re.match(r'(.+)_z(\d+)$', str(key))
            if m:
                vols[m.group(1)].append((int(m.group(2)), key))
        groups = [(v, [k for _, k in sorted(sl)]) for v, sl in sorted(vols.items())]
        return _vol_metrics(groups)

    # --- 3D-IRCADb: patient membership + z-order from tumor_masks/<patient>/ ---
    tm_root = os.path.join(args.ircad_root, 'tumor_masks')
    patients = sorted(
        [d for d in os.listdir(tm_root) if os.path.isdir(os.path.join(tm_root, d))],
        key=lambda s: int(s) if s.isdigit() else s,
    )
    groups = []
    for p in patients:
        idxs = sorted(
            int(os.path.splitext(f)[0])
            for f in os.listdir(os.path.join(tm_root, p))
            if os.path.splitext(f)[0].isdigit()
        )
        groups.append((p, [str(i) for i in idxs if str(i) in collect_preds]))
    return _vol_metrics(groups)


def run_phase1_noadapt_test(args):
    from train_transunet import build_model, set_seed

    os.makedirs(os.path.join('./history', args.exp_name), exist_ok=True)
    log_file = os.path.join('./history', args.exp_name, 'tta_test_log.txt')
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
        force=True,
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('Start phase-1 TransUNet baseline inference.')
    if args.pretrain == '':
        raise ValueError('You must specify --pretrain or --checkpoint for phase-1 baseline test')

    set_seed(args.seed, deterministic=bool(args.deterministic))
    dataloader_group = get_data(args)
    testloader = dataloader_group['testloader']
    logging.info('Test samples: {}'.format(len(testloader.dataset)))

    model = _build_phase1_seg_model(args)
    logging.info(f'Loading phase-1 checkpoint from {args.pretrain}')
    load_checkpoint(model, args.pretrain)
    logging.info('Load Phase-1 Model Finish!')

    if getattr(args, 'noadapt_batchstat', False):
        # Same-setting no-adapt reference for the batch-stat baselines: force target-batch
        # BN statistics (AdaBN) with NO gradient update — matches configure_model(keep_bn_stats=False).
        import torch.nn as _nn
        nbn = 0
        for m in model.modules():
            if isinstance(m, _nn.BatchNorm2d):
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
                nbn += 1
        logging.info('noadapt_batchstat: forced target-batch (AdaBN) statistics on {} BN layers, no gradient'.format(nbn))

    preds3d = {} if getattr(args, 'eval_3d', False) else None
    metrics = val_mode_seg_multi_scale_transunet(
        args,
        testloader,
        model,
        './history/' + args.exp_name,
        visualize=not args.no_visualize,
        collect_preds=preds3d,
    )
    log_results('NO ADAPT PHASE-1 Results:', metrics, logging)
    if preds3d is not None:
        compute_and_log_3d_metrics(preds3d, args, logging, 'PHASE1-NOADAPT')
    logging.info('Testing process completed.')


def run_phase1_shape_moment_test(args):
    """Baseline: shape-moment TTA on the PHASE-1 vanilla TransUNet (seg loss only)."""
    from train_transunet import build_model, set_seed
    from adapt.shape_moment_phase1_adapter import setup_tta as shape_p1_setup

    os.makedirs(os.path.join('./history', args.exp_name), exist_ok=True)
    log_file = os.path.join('./history', args.exp_name, 'tta_test_log.txt')
    logging.basicConfig(filename=log_file, level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('Start PHASE-1 shape_moment TTA (shape-guided seg loss only).')
    if args.pretrain == '':
        raise ValueError('You must specify --pretrain or --checkpoint for the phase-1 shape_moment baseline')

    set_seed(args.seed, deterministic=bool(args.deterministic))
    testloader = get_data(args)['testloader']
    logging.info('Test samples: {}'.format(len(testloader.dataset)))

    model = _build_phase1_seg_model(args)
    logging.info(f'Loading phase-1 checkpoint from {args.pretrain}')
    load_checkpoint(model, args.pretrain)
    logging.info('Load Phase-1 Model Finish!')

    affine_layers = parse_affine_layers_arg(args.trainable_affine_layers)
    logging.info('shape_moment_phase1 trainable affine: {}'.format(affine_layers if affine_layers is not None else 'all'))
    tta_model = shape_p1_setup(model, lr=args.tta_lr, steps=args.tta_steps, episodic=True,
                               trainable_affine_layers=affine_layers, keep_bn_stats=args.gda_keep_bn_stats)
    summarize_tta_params(tta_model, logging)

    preds3d = {} if getattr(args, 'eval_3d', False) else None
    metrics = val_mode_seg_multi_scale_transunet(
        args, testloader, tta_model, './history/' + args.exp_name,
        visualize=not args.no_visualize, collect_preds=preds3d,
    )
    log_results('PHASE-1 SHAPE_MOMENT Results:', metrics, logging)
    if preds3d is not None:
        compute_and_log_3d_metrics(preds3d, args, logging, 'PHASE1-SHAPE_MOMENT')
    logging.info('Testing process completed.')


def run_phase1_pttea_test(args):
    """PTEA (ICCV 2025): energy-guided TTA of the phase-1 seg model using a FROZEN
    source-trained shape-energy model (--pttea_energy_dir). Adapts BN affine only."""
    from train_transunet import set_seed
    from networks.energy_model import ShapeEnergyModel
    from adapt.pttea_phase1_adapter import setup_tta as pttea_setup

    os.makedirs(os.path.join('./history', args.exp_name), exist_ok=True)
    log_file = os.path.join('./history', args.exp_name, 'tta_test_log.txt')
    logging.basicConfig(filename=log_file, level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('Start PHASE-1 PTEA (energy adaptation, arch={}).'.format(getattr(args, 'arch', 'transunet')))
    if args.pretrain == '':
        raise ValueError('You must specify --pretrain (phase-1 seg checkpoint) for PTEA')
    if not args.pttea_energy_dir:
        raise ValueError('You must specify --pttea_energy_dir (source-trained energy model) for PTEA')

    set_seed(args.seed, deterministic=bool(args.deterministic))
    testloader = get_data(args)['testloader']
    logging.info('Test samples: {}'.format(len(testloader.dataset)))

    model = _build_phase1_seg_model(args)
    load_checkpoint(model, args.pretrain)
    logging.info('Load Phase-1 Model Finish!')

    energy = ShapeEnergyModel(inshape=(args.h, args.w), num_classes=args.output_class,
                              patch_size=args.pttea_patch_size).cuda()
    energy.load_state_dict(torch.load(args.pttea_energy_dir, map_location='cpu'))
    logging.info('Loaded PTEA energy model from {}'.format(args.pttea_energy_dir))

    affine_layers = parse_affine_layers_arg(args.trainable_affine_layers)
    logging.info('pttea_phase1 trainable affine: {}'.format(affine_layers if affine_layers is not None else 'all'))
    tta_model = pttea_setup(model, energy, lr=args.tta_lr, steps=args.tta_steps, episodic=True,
                            trainable_affine_layers=affine_layers)
    summarize_tta_params(tta_model, logging)

    preds3d = {} if getattr(args, 'eval_3d', False) else None
    metrics = val_mode_seg_multi_scale_transunet(
        args, testloader, tta_model, './history/' + args.exp_name,
        visualize=not args.no_visualize, collect_preds=preds3d,
    )
    log_results('PHASE-1 PTEA Results:', metrics, logging)
    if preds3d is not None:
        compute_and_log_3d_metrics(preds3d, args, logging, 'PHASE1-PTEA')
    logging.info('Testing process completed.')


def run_phase1_shapedict_test(args):
    """Shape-Dictionary SDG-TTA (Liu et al., AAAI 2023): dual-consistency test-time
    adaptation of a source-trained ShapeDictUNet (--pretrain), whose learned shape
    dictionary lives at dictionary.npy alongside the checkpoint. BN affine only."""
    from train_transunet import set_seed
    from adapt.shape_dict_phase1_adapter import setup_tta as sd_setup

    os.makedirs(os.path.join('./history', args.exp_name), exist_ok=True)
    log_file = os.path.join('./history', args.exp_name, 'tta_test_log.txt')
    logging.basicConfig(filename=log_file, level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('Start PHASE-1 Shape-Dictionary SDG-TTA (arch={}).'.format(getattr(args, 'arch', 'unet')))
    if args.pretrain == '':
        raise ValueError('You must specify --pretrain (ShapeDictUNet checkpoint from train_shapedict_unet.py)')
    dict_path = os.path.join(os.path.dirname(args.pretrain), 'dictionary.npy')
    if not os.path.exists(dict_path):
        raise ValueError('dictionary.npy not found next to the checkpoint: {}'.format(dict_path))

    set_seed(args.seed, deterministic=bool(args.deterministic))
    testloader = get_data(args)['testloader']
    logging.info('Test samples: {}'.format(len(testloader.dataset)))

    D = np.load(dict_path)
    logging.info('Loaded shape dictionary {} {}'.format(dict_path, D.shape))
    if getattr(args, 'arch', 'transunet') == 'unet':
        from networks.unet import ResNet50UNet
        from networks.shapedict_unet import ShapeDictUNet
        base = ResNet50UNet(n_classes=args.output_class, pretrained=False).cuda()
        model = ShapeDictUNet(base, torch.from_numpy(D), n_classes=args.output_class).cuda()
    else:
        from train_transunet import build_model
        from networks.shapedict_transunet import ShapeDictTransUNet
        base = build_model(args)
        model = ShapeDictTransUNet(base, torch.from_numpy(D), n_classes=args.output_class).cuda()
    load_checkpoint(model, args.pretrain)
    logging.info('Load ShapeDict Model ({}) Finish!'.format(getattr(args, 'arch', 'transunet')))

    affine_layers = parse_affine_layers_arg(args.trainable_affine_layers)
    episodic = not args.shapedict_online
    logging.info('shape_dict_phase1 affine: {} | online={} | steps={} | lr={} | noise={}'.format(
        affine_layers if affine_layers is not None else 'all', args.shapedict_online, args.tta_steps,
        args.tta_lr, args.shapedict_noise))
    tta_model = sd_setup(model, lr=args.tta_lr, steps=args.tta_steps, episodic=episodic,
                         trainable_affine_layers=affine_layers, keep_bn_stats=args.gda_keep_bn_stats,
                         noise_std=args.shapedict_noise)
    summarize_tta_params(tta_model, logging)

    preds3d = {} if getattr(args, 'eval_3d', False) else None
    metrics = val_mode_seg_multi_scale_transunet(
        args, testloader, tta_model, './history/' + args.exp_name,
        visualize=not args.no_visualize, collect_preds=preds3d,
    )
    log_results('PHASE-1 Shape-Dictionary Results:', metrics, logging)
    if preds3d is not None:
        compute_and_log_3d_metrics(preds3d, args, logging, 'PHASE1-SHAPEDICT')
    logging.info('Testing process completed.')


def run_prep_gda_test(args):
    """global_descriptor_adaptor: test-time adaptation of a prepared PrepTransUNet
    guided by its FROZEN probabilistic Global Descriptor heads. `--pretrain`/
    `--checkpoint` must point to a prepared checkpoint (train_prep.py)."""
    from train_transunet import build_model, set_seed
    from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
    from networks.prep_transunet import PrepTransUNet
    from train_prep import load_checkpoint as load_prep_ckpt
    from utils.global_descriptors import resolve_active
    from adapt.global_descriptor_adapter import setup_tta as gda_setup

    os.makedirs(os.path.join('./history', args.exp_name), exist_ok=True)
    log_file = os.path.join('./history', args.exp_name, 'tta_test_log.txt')
    logging.basicConfig(filename=log_file, level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('Start global_descriptor_adaptor TTA (mode={}, continual={}).'.format(
        args.gda_mode, bool(args.gda_continual)))
    if args.pretrain == '':
        raise ValueError('You must specify --pretrain/--checkpoint pointing to a prepared checkpoint (train_prep.py)')

    set_seed(args.seed, deterministic=bool(args.deterministic))
    testloader = get_data(args)['testloader']
    logging.info('Test samples: {}'.format(len(testloader.dataset)))

    base = build_model(args)
    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.output_class
    config_vit.n_skip = args.n_skip
    if args.vit_name.find('R50') != -1:
        config_vit.patches.grid = (int(args.w / args.vit_patches_size), int(args.h / args.vit_patches_size))
    active = resolve_active(None if str(args.gda_descriptors).lower() == 'all' else args.gda_descriptors)
    model = PrepTransUNet(base, config_vit, n_classes=args.output_class, active_descriptors=active).cuda()

    logging.info(f'Loading prepared checkpoint from {args.pretrain}')
    load_prep_ckpt(args.pretrain, model)
    logging.info('Load prepared model finish. Active descriptors: {}'.format(active))

    affine_layers = parse_affine_layers_arg(args.trainable_affine_layers)
    logging.info('gda trainable affine: {} (GDM heads frozen)'.format(
        affine_layers if affine_layers is not None else 'all'))
    tta_model = gda_setup(
        model, active=active, n_classes=args.output_class, lr=args.tta_lr, steps=args.tta_steps,
        episodic=not args.gda_continual, mode=args.gda_mode, trainable_affine_layers=affine_layers,
        lambda_ent=args.gda_lambda_ent, lambda_corr=args.gda_lambda_corr,
        lambda_global=args.gda_lambda_global, lambda_view=args.gda_lambda_view,
        lambda_anchor=args.gda_lambda_anchor, ent_thresh=args.gda_ent_thresh,
        unc_thresh=args.gda_unc_thresh, min_fg=args.gda_min_fg, log_interval=args.gda_log_interval)
    summarize_tta_params(tta_model, logging)

    preds3d = {} if getattr(args, 'eval_3d', False) else None
    metrics = val_mode_seg_multi_scale_transunet(
        args, testloader, tta_model, './history/' + args.exp_name,
        visualize=not args.no_visualize, collect_preds=preds3d,
    )
    log_results('GLOBAL_DESCRIPTOR_ADAPTOR Results (mode={}):'.format(args.gda_mode), metrics, logging)
    tta_model.log_summary(logging)
    if preds3d is not None:
        compute_and_log_3d_metrics(preds3d, args, logging, 'PREP-GDA')
    logging.info('Testing process completed.')


def run_prep_gated_gda_test(args):
    """gated_global_descriptor_adaptor: frozen-teacher, reliability-gated TTA of a
    prepared PrepTransUNet. `--pretrain`/`--checkpoint` -> prepared checkpoint."""
    from train_transunet import build_model, set_seed
    from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
    from networks.prep_transunet import PrepTransUNet
    from train_prep import load_checkpoint as load_prep_ckpt, infer_is_rgb
    from utils.global_descriptors import resolve_active
    from adapt.gated_gda_adapter import setup_tta as ggda_setup

    os.makedirs(os.path.join('./history', args.exp_name), exist_ok=True)
    log_file = os.path.join('./history', args.exp_name, 'tta_test_log.txt')
    logging.basicConfig(filename=log_file, level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', force=True)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info('Start gated_global_descriptor_adaptor (mode={}, continual={}).'.format(
        args.ggda_mode, bool(args.gda_continual)))
    if args.pretrain == '':
        raise ValueError('You must specify --pretrain/--checkpoint pointing to a prepared checkpoint (train_prep.py)')

    set_seed(args.seed, deterministic=bool(args.deterministic))
    testloader = get_data(args)['testloader']
    logging.info('Test samples: {}'.format(len(testloader.dataset)))

    active = resolve_active(None if str(args.gda_descriptors).lower() == 'all' else args.gda_descriptors)
    if getattr(args, 'arch', 'transunet') == 'unet':
        from networks.unet import ResNet50UNet
        from networks.prep_unet import PrepUNet
        base = ResNet50UNet(n_classes=args.output_class, pretrained=False).cuda()
        model = PrepUNet(base, n_classes=args.output_class, active_descriptors=active).cuda()
    else:
        base = build_model(args)
        config_vit = CONFIGS_ViT_seg[args.vit_name]
        config_vit.n_classes = args.output_class
        config_vit.n_skip = args.n_skip
        if args.vit_name.find('R50') != -1:
            config_vit.patches.grid = (int(args.w / args.vit_patches_size), int(args.h / args.vit_patches_size))
        model = PrepTransUNet(base, config_vit, n_classes=args.output_class, active_descriptors=active).cuda()
    logging.info('Loading prepared checkpoint from {} (arch={})'.format(args.pretrain, getattr(args, 'arch', 'transunet')))
    load_prep_ckpt(args.pretrain, model)

    affine_layers = parse_affine_layers_arg(args.trainable_affine_layers)
    gate_kwargs = dict(u_scale=args.ggda_gate_u_scale, i_scale=args.ggda_gate_i_scale,
                       compat_min=args.ggda_gate_compat_min, disagree_max=args.ggda_gate_disagree_max,
                       gn_min=args.ggda_gate_gn_min)
    tta_model = ggda_setup(
        model, prep_ckpt_path=args.pretrain, active=active, n_classes=args.output_class,
        lr=args.tta_lr, steps=args.tta_steps, episodic=not args.gda_continual, mode=args.ggda_mode,
        trainable_affine_layers=affine_layers, is_rgb=infer_is_rgb(args.data), num_aug=args.ggda_num_aug,
        lambda_ent=args.gda_lambda_ent, lambda_corr=args.gda_lambda_corr, lambda_global=args.gda_lambda_global,
        lambda_view=args.gda_lambda_view, lambda_anchor=args.gda_lambda_anchor,
        ent_thresh=args.gda_ent_thresh, min_fg=args.gda_min_fg, gate_skip_thresh=args.ggda_gate_skip_thresh,
        log_interval=args.gda_log_interval, gate_kwargs=gate_kwargs, keep_bn_stats=args.gda_keep_bn_stats,
        full_params=args.gda_full_params,
        teacher_ema=(args.gda_byol_momentum if getattr(args, 'gda_byol', False)
                     else (args.ggda_teacher_ema if getattr(args, 'ggda_teacher_ema', 0.0) > 0 else None)),
        no_gate=bool(getattr(args, 'ggda_no_gate', False)),
        byol=bool(getattr(args, 'gda_byol', False)), byol_hidden=args.gda_byol_hidden,
        teacher_anchor=args.gda_byol_teacher_anchor)
    summarize_tta_params(tta_model, logging)

    preds3d = {} if getattr(args, 'eval_3d', False) else None
    metrics = val_mode_seg_multi_scale_transunet(
        args, testloader, tta_model, './history/' + args.exp_name,
        visualize=not args.no_visualize, collect_preds=preds3d,
    )
    log_results('GATED_GDA Results (mode={}):'.format(args.ggda_mode), metrics, logging)
    tta_model.log_summary(logging)
    if preds3d is not None:
        compute_and_log_3d_metrics(preds3d, args, logging, 'PREP-GATED-GDA')
    logging.info('Testing process completed.')


def build_setup_kwargs(args, affine_layers):
    setup_kwargs = dict(
        lr=args.tta_lr,
        steps=args.tta_steps,
        episodic=True,
        lambda_cls=args.lambda_cls,
        lambda_mask=args.lambda_mask,
        lambda_att=args.lambda_att,
        lambda_corr=args.lambda_corr,
        lambda_dual=args.lambda_dual,
        trainable_affine_layers=affine_layers,
    )
    if args.adapter == 'eata':
        setup_kwargs.update(
            e_margin=args.eata_e_margin,
            d_margin=args.eata_d_margin,
            fisher_alpha=args.eata_fisher_alpha,
        )
    elif args.adapter == 'sar':
        setup_kwargs.update(batch_size=args.batch_size, e_margin=args.sar_e_margin)
    elif args.adapter == 'cotta':
        setup_kwargs.update(
            mt_alpha=args.cotta_mt_alpha,
            rst_m=args.cotta_rst,
            ap=args.cotta_ap,
            num_aug=args.cotta_num_aug,
            image_size=args.w,
            optimizer_name=args.cotta_optimizer,
        )
        if affine_layers is None:
            setup_kwargs['trainable_affine_layers'] = None
    return setup_kwargs


def run_tta_test(args, model):
    os.makedirs(os.path.join('./history', args.exp_name), exist_ok=True)
    log_file = os.path.join('./history', args.exp_name, 'tta_test_log.txt')
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
        force=True,
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    if args.pretrain == '':
        raise ValueError('You must specify --pretrain for TTA test')

    base_model = torch.nn.DataParallel(model)
    logging.info(f'Loading pretrained weights from {args.pretrain}')
    load_checkpoint(base_model, args.pretrain)
    logging.info('Load Pre-trained Model Finish!')

    dataloader_group = get_data(args)
    testloader = dataloader_group['testloader']
    label_dic = get_cls_label(args)
    logging.info('Classification label source: {}'.format(args.cls_label_source))
    logging.info('Classification labels loaded: {}'.format(len(label_dic)))

    if args.adapter == 'noadapt_phase2':
        logging.info('=========================================')
        logging.info('Start Testing WITHOUT Adaptation on phase-2 model!')
        logging.info('=========================================')
        preds3d = {} if getattr(args, 'eval_3d', False) else None
        metrics = val_mode_seg_multi_scale(
            args,
            testloader,
            base_model,
            './history/' + args.exp_name,
            test=True,
            ph2=args.ph2_test,
            logging=logging,
            cls_dic=label_dic,
            collect_preds=preds3d,
        )
        log_results('NO ADAPT PHASE-2 Results:', metrics, logging)
        if preds3d is not None:
            compute_and_log_3d_metrics(preds3d, args, logging, 'PHASE2-NOADAPT')
        logging.info('=========================================')
        logging.info('Testing process completed.')
        return

    logging.info('=========================================')
    logging.info(f'Setting up {args.adapter.upper()} TTA framework...')

    tta_model = torch.nn.DataParallel(model)
    load_checkpoint(tta_model, args.pretrain)
    log_tta_loss_config(args, logging)

    affine_layers = parse_affine_layers_arg(args.trainable_affine_layers)
    if affine_layers is None:
        logging.info('TTA trainable parameters: all model parameters')
    else:
        logging.info(f'TTA trainable affine layer types: {affine_layers}')

    setup_tta = get_adapter_setup(args.adapter)
    tta_model = setup_tta(tta_model, **build_setup_kwargs(args, affine_layers))
    summarize_tta_params(tta_model, logging)

    logging.info('Start Test-Time Adaptation!')
    logging.info('=========================================')
    preds3d = {} if getattr(args, 'eval_3d', False) else None
    metrics = val_mode_seg_multi_scale(
        args,
        testloader,
        tta_model,
        './history/' + args.exp_name,
        test=True,
        ph2=args.ph2_test,
        logging=logging,
        cls_dic=label_dic,
        collect_preds=preds3d,
    )
    log_results('AFTER TTA Results:', metrics, logging)
    if preds3d is not None:
        compute_and_log_3d_metrics(preds3d, args, logging, 'PHASE3-TENT')
    logging.info('=========================================')
    logging.info('Testing process completed.')


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_name', type=str, required=True)
    parser.add_argument('--pretrain', type=str, default='', help='Path to phase-1 or phase-2 model weights')
    parser.add_argument('--checkpoint', type=str, default='', help='Alias for --pretrain, useful for phase-1 baseline')
    parser.add_argument('--adapter', type=str, default='tent',
                        choices=['noadapt_phase1', 'noadapt_phase2', 'tent', 'eata', 'sar', 'cotta', 'shape_moment', 'shape_moment_phase1', 'tent_phase1', 'sar_phase1', 'eata_phase1', 'cotta_phase1', 'grata_phase1', 'pttea_phase1', 'detta_phase1', 'shape_dict_phase1', 'global_descriptor_adaptor', 'gated_global_descriptor_adaptor'])
    parser.add_argument('--tta_lr', type=float, default=0.0001)
    parser.add_argument('--tta_steps', type=int, default=1)
    parser.add_argument('--print_time', action='store_true')

    parser.add_argument('--lambda_cls', type=float, default=1.0)
    parser.add_argument('--lambda_mask', type=float, default=1.0)
    parser.add_argument('--lambda_att', type=float, default=1.0)
    parser.add_argument('--lambda_corr', type=float, default=1.0)
    parser.add_argument('--lambda_dual', type=float, default=1.0)

    parser.add_argument('--data', type=str, default=None)
    parser.add_argument('--random_resize', action='store_true')
    parser.add_argument('--isic_root', type=str, default=data_path('GSTransUNet/ISIC2017'))
    parser.add_argument('--ph2_root', type=str, default=data_path('GSTransUNet/PH2/PH2Dataset'))
    parser.add_argument('--ddti_root', type=str, default=data_path('GSTransUNet/Ultrasound/DDTI/2_preprocessed_data/stage1'))
    parser.add_argument('--tn3k_root', type=str, default=data_path('GSTransUNet/Ultrasound/TN3K/tn3k'))
    parser.add_argument('--crag_root', type=str, default=data_path('Pathology/CRAG'))
    parser.add_argument('--glas_root', type=str, default=data_path('Pathology/GlaS/Warwick_QU_Dataset'))
    parser.add_argument('--lits_root', type=str, default=data_path('GSTransUNet/LITS'))
    parser.add_argument('--ircad_root', type=str, default=data_path('GSTransUNet/3D-IRCADB'))
    parser.add_argument('--lits_empty_frac', type=float, default=0.2)
    parser.add_argument('--lits_val_mod', type=int, default=10)
    parser.add_argument('--ircad_liver_only', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--shenzhen_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Shenzhen'))
    parser.add_argument('--mmwhs_root', type=str, default=data_path('MMWHS/npy'))
    parser.add_argument('--mmwhs_nii_root', type=str, default=data_path('MMWHS/test_nii'), help='MM-WHS 3D NIfTI test volumes (for --data mmwhs_ct3d --eval_3d)')
    parser.add_argument('--ggda_teacher_ema', type=float, default=0.0, help='gated-GDA ablation: 0 = frozen teacher (current); >0 = EMA-updated mean-teacher momentum (e.g. 0.99)')
    parser.add_argument('--ggda_no_gate', action=argparse.BooleanOptionalAction, default=False, help='gated-GDA ablation: disable the reliability gate -> uniform per-descriptor weight (w_k=1), keeping all loss terms (full mode)')
    parser.add_argument('--gda_byol', action=argparse.BooleanOptionalAction, default=False, help='BYOL-GDA: asymmetric predictor on the student descriptor branch + EMA teacher (momentum --gda_byol_momentum) + leaky teacher->source anchor. Use with --gda_continual for the intended continual setting.')
    parser.add_argument('--gda_byol_momentum', type=float, default=0.99, help='BYOL-GDA EMA-teacher momentum tau (only used when --gda_byol)')
    parser.add_argument('--gda_byol_hidden', type=int, default=32, help='BYOL-GDA predictor hidden width')
    parser.add_argument('--gda_byol_teacher_anchor', type=float, default=0.01, help='BYOL-GDA leaky teacher->source anchor coefficient per EMA step (0=off)')
    parser.add_argument('--noadapt_batchstat', action='store_true', help='noadapt_phase1: force target-batch (AdaBN) BN statistics, no gradient — same-setting no-adapt reference for the batch-stat baselines')
    parser.add_argument('--montgomery_root', type=str, default=data_path('GSTransUNet/ChestX-ray/Montgomery'))
    parser.add_argument('--sz_val_mod', type=int, default=10)
    parser.add_argument('--ph2_test', action='store_true')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--fold', type=int, default=None)
    parser.add_argument('--w', type=int, default=224)
    parser.add_argument('--h', type=int, default=224)
    parser.add_argument('--output_class', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--label_data', type=int, default=2000)
    parser.add_argument('--unlabel_data', type=int, default=1320)
    parser.add_argument('--train_mode', default='seg+cls+dual')
    parser.add_argument('--trainable_affine_layers', nargs='+', default=['ln', 'gn'])
    parser.add_argument('--no_visualize', action='store_true')
    parser.add_argument('--eval_3d', action=argparse.BooleanOptionalAction, default=False,
                        help='Stack per-slice preds into per-patient 3D volumes (3D-IRCADb) and report 3D Dice + HD95 over the full volume')
    parser.add_argument('--tta_batch_slices', type=int, default=1,
                        help='#slices per TTA batch for 3D eval loaders (mmwhs_*3d / 3d-ircadb); 1 = per-slice baseline. '
                             'The adapter adapts jointly over the batch (x6 flip/rot views); ablation of TTA batch size.')

    parser.add_argument('--cls_label_source', choices=['origin', 'heuristic', 'none', 'coarse_mask', 'fg_ratio_label'], default='heuristic')
    parser.add_argument('--cls_heuristic',
                        choices=['fg_ratio', 'bbox_ratio', 'lesion_skin_contrast', 'boundary_sharpness', 'none'],
                        default='fg_ratio')
    parser.add_argument('--cls_heuristic_threshold', type=float, default=0.5)

    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--deterministic', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--n_skip', type=int, default=3)
    parser.add_argument('--vit_name', type=str, default='R50-ViT-B_16')
    parser.add_argument('--vit_patches_size', type=int, default=16)
    parser.add_argument('--pretrained_npz', type=str, default=vit_npz_path())
    parser.add_argument('--load_imagenet_pretrain', action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument('--eata_e_margin', type=float, default=0.5)
    parser.add_argument('--eata_d_margin', type=float, default=0.05)
    parser.add_argument('--eata_fisher_alpha', type=float, default=2000.0)
    parser.add_argument('--sar_e_margin', type=float, default=0.5)
    parser.add_argument('--cotta_mt_alpha', type=float, default=0.999)
    parser.add_argument('--cotta_rst', type=float, default=0.01)
    parser.add_argument('--cotta_ap', type=float, default=0.7)
    parser.add_argument('--cotta_num_aug', type=int, default=4)
    parser.add_argument('--cotta_optimizer', type=str, default='Adam', choices=['Adam', 'SGD'])

    # global_descriptor_adaptor (prep-guided TTA)
    parser.add_argument('--gda_mode', type=str, default='full',
                        choices=['source_only', 'entropy_only', 'global_only', 'full'])
    parser.add_argument('--gda_continual', action='store_true', help='continual (no per-sample reset); default episodic')
    parser.add_argument('--gda_lambda_ent', type=float, default=1.0)
    parser.add_argument('--gda_lambda_corr', type=float, default=1.0)
    parser.add_argument('--gda_lambda_global', type=float, default=1.0)
    parser.add_argument('--gda_lambda_view', type=float, default=1.0)
    parser.add_argument('--gda_lambda_anchor', type=float, default=0.0, help='optional source-weight L2 (0=off)')
    parser.add_argument('--gda_ent_thresh', type=float, default=0.5, help='selective-entropy pixel threshold')
    parser.add_argument('--gda_unc_thresh', type=float, default=10.0, help='max mean teacher descriptor std for reliability')
    parser.add_argument('--gda_min_fg', type=float, default=0.005, help='min foreground fraction for a valid sample')
    parser.add_argument('--gda_descriptors', type=str, default='all')
    parser.add_argument('--gda_log_interval', type=int, default=50)

    # gated_global_descriptor_adaptor (frozen-teacher, reliability-gated)
    parser.add_argument('--ggda_mode', type=str, default='full',
                        choices=['source_only', 'entropy_only', 'ungated_global', 'gated_global', 'full'])
    parser.add_argument('--ggda_num_aug', type=int, default=4, help='appearance views the teacher averages over')
    parser.add_argument('--ggda_gate_skip_thresh', type=float, default=0.1, help='skip adaptation if mean w_k below this')
    parser.add_argument('--ggda_gate_u_scale', type=float, default=2.0)
    parser.add_argument('--ggda_gate_i_scale', type=float, default=1.0)
    parser.add_argument('--ggda_gate_compat_min', type=float, default=-0.5)
    parser.add_argument('--ggda_gate_disagree_max', type=float, default=15.0)
    parser.add_argument('--ggda_gate_gn_min', type=float, default=1e-8, help='grad-norm floor: descriptor invalid if ||grad|| < this')
    parser.add_argument('--arch', type=str, default='transunet', choices=['transunet', 'unet'],
                        help='gated_global_descriptor_adaptor backbone: PrepTransUNet or PrepUNet (ResNet50-UNet)')
    parser.add_argument('--gda_keep_bn_stats', action='store_true',
                        help='keep SOURCE BatchNorm running stats (adapt BN affine by gradient only; no batch-stat recalibration)')
    parser.add_argument('--gda_full_params', action='store_true',
                        help='adapt ALL student params (conv/decoder/head + norm), not just norm affine; GDM prior heads stay frozen')
    parser.add_argument('--shapedict_online', action=argparse.BooleanOptionalAction, default=True,
                        help='Shape-Dict: online/continual adaptation (paper native). --no-shapedict_online = episodic reset per sample.')
    parser.add_argument('--shapedict_noise', type=float, default=0.1, help='Shape-Dict: Gaussian input-noise magnitude for the perturbations')
    parser.add_argument('--pttea_energy_dir', type=str, default='', help='PTEA: path to source-trained shape-energy model')
    parser.add_argument('--pttea_patch_size', type=int, default=14, help='PTEA energy patch divisor (224//14=16 downsample -> 14x14 grid)')
    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    args.mixup = 0.0
    args.att_loss = 0.0
    args.cs_loss = 0.0
    args.ac_loss = 0.0
    args.ds = 0.0
    args.swin = False
    if not args.pretrain and args.checkpoint:
        args.pretrain = args.checkpoint
    if args.data is None:
        args.data = 'ph2' if args.adapter == 'noadapt_phase1' else 'isic'
    if 'ph' in args.data.lower():
        args.ph2_test = True
    if args.eval_3d:
        # full-volume slice-by-slice: keep every slice (incl. empty) so volumes stack correctly
        args.ircad_liver_only = False

    if args.adapter == 'noadapt_phase1':
        run_phase1_noadapt_test(args)
        sys.exit(0)

    if args.adapter == 'shape_moment_phase1':
        run_phase1_shape_moment_test(args)
        sys.exit(0)

    if args.adapter in ('tent_phase1', 'sar_phase1', 'eata_phase1', 'cotta_phase1', 'grata_phase1'):
        run_phase1_original_tta_test(args, args.adapter.replace('_phase1', ''))
        sys.exit(0)

    if args.adapter == 'pttea_phase1':
        run_phase1_pttea_test(args)
        sys.exit(0)

    if args.adapter == 'detta_phase1':
        run_phase1_detta_test(args)
        sys.exit(0)

    if args.adapter == 'shape_dict_phase1':
        run_phase1_shapedict_test(args)
        sys.exit(0)

    if args.adapter == 'global_descriptor_adaptor':
        run_prep_gda_test(args)
        sys.exit(0)

    if args.adapter == 'gated_global_descriptor_adaptor':
        run_prep_gated_gda_test(args)
        sys.exit(0)

    from model.train_phase2 import net as phase2_model

    run_tta_test(args, phase2_model)
