#!/usr/bin/env bash
# =============================================================================
# Phase 1 — train vanilla TransUNet (R50+ViT-B_16) on ISIC 2017 (segmentation only)
#   loss = 0.5*CE + 0.5*Dice, SGD + poly LR, ImageNet-pretrained ViT.
#   Produces the stage-1 checkpoint used to initialize Phase 2.
#
# NOTE: the stage-1 checkpoint usually already exists at
#   history/transunet_isic_stage1/last_epoch_101.pth
# so you normally do NOT need to rerun this (it is the slowest phase).
# =============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

CUDA_VISIBLE_DEVICES=0 python train_transunet.py \
  --exp_name transunet_isic_stage1 \
  --data isic \
  --epoch 101

# Output: history/transunet_isic_stage1/{best_model.pth,last_epoch_101.pth}
