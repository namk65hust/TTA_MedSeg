#!/usr/bin/env bash
# =============================================================================
# Phase 3 — test-time adaptation (TENT) of the Phase-2 model on PH2.
#   BEST tent config found in this study:
#     - losses: mask + cls entropy + correlation (lambda_corr=10), att/dual OFF
#     - correlation fg/bg balance: CORR_FG_WEIGHT=0.5 (balanced; adapter default)
#     - adapt LayerNorm + GroupNorm affine params only (--trainable_affine_layers ln gn)
#     - 5 adaptation steps per image, episodic reset
#
# Points at the Phase-2 checkpoint produced by phase2_train.sh. Phase 2 saves
# under history/<month>_<day>/<exp>/, so we default to today's date; override
# with the PHASE2_CKPT env var if you trained on a different day, e.g.:
#   PHASE2_CKPT=history/6_29/tu_phase2_fgratio_seeCLS_lr1e5_clsw0p5/last_epoch_20.pth \
#     bash script/3phase/phase3_tent_tta.sh
# =============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

MD="$(python -c 'import datetime; d=datetime.datetime.now(); print(f"{d.month}_{d.day}")')"
PHASE2_CKPT="${PHASE2_CKPT:-history/6_29/tu_phase2_fgratio_seeCLS_lr1e5_clsw0p5/last_epoch_20.pth}"
#PH2 Best phase 2 checkpoint: history/6_29/tu_phase2_fgratio_seeCLS_lr1e5_clsw0p5/last_epoch_20.pth

if [ ! -f "$PHASE2_CKPT" ]; then
  echo "ERROR: Phase-2 checkpoint not found: $PHASE2_CKPT"
  echo "Run phase2_train.sh first, or set PHASE2_CKPT=<path> explicitly."
  exit 1
fi
echo "Using Phase-2 checkpoint: $PHASE2_CKPT"

CORR_FG_WEIGHT=0.5 CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
  --exp_name phase3_tent_fgratio_clsw0p5 \
  --adapter tent \
  --pretrain "$PHASE2_CKPT" \
  --data ph2 --ph2_test \
  --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.5 \
  --lambda_mask 1 --lambda_cls 1 --lambda_att 0 --lambda_corr 10 --lambda_dual 0 \
  --trainable_affine_layers ln gn \
  --tta_steps 5

# Output: history/phase3_tent_fgratio_clsw0p5/tta_test_log.txt
