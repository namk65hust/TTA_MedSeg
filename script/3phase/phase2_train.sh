#!/usr/bin/env bash
# =============================================================================
# Phase 2 — multi-task ("MT-like") fine-tune from the Phase-1 checkpoint.
#   BEST config found in this study:
#     - seeCLS  : --cls_attention_mode full
#     - pseudo-CLS label: fg_ratio (lesion area fraction) thresholded at 0.5
#     - cls_weight = 0.5   (peak of the cls_weight sweep; inverted-U)
#     - base_lr  = 1e-5, 20 epochs, all params trainable (--train_mode_params full)
#   -> strongest no-adapt model: PH2 Dice 0.9347 / Jaccard 0.8839.
# =============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

STAGE1="${STAGE1:-history/transunet_isic_stage1/last_epoch_101.pth}"
EXP_NAME="${EXP_NAME:-tu_phase2_fgratio_seeCLS_lr1e5_clsw0p5}"

CUDA_VISIBLE_DEVICES=0 python train_transunet_phase2.py \
  --exp_name "$EXP_NAME" \
  --data isic \
  --stage1_pth "$STAGE1" \
  --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.5 \
  --cls_weight 0.5 \
  --train_mode_params full \
  --cls_attention_mode full \
  --base_lr 1e-5 \
  --epoch 20

# Output: history/<month>_<day>/$EXP_NAME/{best_model.pth,last_epoch_20.pth}
