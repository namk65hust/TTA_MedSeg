# 3-phase pipeline (best configuration)

Reproduces the best pipeline found in this study: vanilla TransUNet → multi-task
fine-tune → tent test-time adaptation, evaluated cross-domain ISIC → PH2.

Run from the **repo root** (the scripts `cd` there themselves):

```bash
bash script/3phase/phase1_train.sh     # (optional) reproduce stage-1; checkpoint usually exists
bash script/3phase/phase2_train.sh     # train the best Phase-2 model
bash script/3phase/phase3_tent_tta.sh  # tent TTA of the Phase-2 model on PH2
# or, Phase 2 + Phase 3 in one go:
bash script/3phase/run_all.sh
```

## Phases

| Phase | Script | What it does | Output |
|---|---|---|---|
| 1 | `phase1_train.sh` | Vanilla TransUNet on ISIC (`0.5*CE + 0.5*Dice`, SGD, ImageNet ViT). | `history/transunet_isic_stage1/last_epoch_101.pth` |
| 2 | `phase2_train.sh` | MT-like fine-tune: seeCLS, **fg_ratio** pseudo-CLS, **cls_weight=0.5**, lr 1e-5, 20 ep. | `history/<m_d>/tu_phase2_fgratio_seeCLS_lr1e5_clsw0p5/last_epoch_20.pth` |
| 3 | `phase3_tent_tta.sh` | **tent** TTA on PH2: mask+cls entropy + correlation(λ=10, `CORR_FG_WEIGHT=0.5`), att/dual off, adapt `ln gn`, 5 steps. | `history/phase3_tent_fgratio_clsw0p5/tta_test_log.txt` |

## Best no-adapt results (PH2, cross-domain), for reference

| Model | Dice | Jaccard |
|---|---|---|
| Phase 1 (TransUNet) | 0.9235 | 0.8643 |
| Phase 2 (this config) | **0.9347** | **0.8839** |

## Notes
- Phase 2 writes under a date prefix `history/<month>_<day>/...`. Phase 3 defaults
  to **today's** date; if you train Phase 2 and run Phase 3 on different days, pass
  the checkpoint explicitly: `PHASE2_CKPT=<path> bash script/3phase/phase3_tent_tta.sh`.
- Key env overrides: `STAGE1`, `EXP_NAME` (phase 2); `PHASE2_CKPT`, `CORR_FG_WEIGHT` (phase 3).
- `script/` is git-ignored in this repo, so these files are local-only.
