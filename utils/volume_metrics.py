import os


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
