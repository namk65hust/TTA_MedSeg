#!/bin/bash
# Phase-3 TTA on Montgomery for the best CXR phase-2 checkpoint
# (seeCLS, fg_ratio@0.1, cls_weight 0.5). Adapters: tent, eata, sar.
# Baseline TTA config: mask+cls entropy (att/corr/dual off), tta_steps 5, ln+gn.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
CKPT2=history/7_5/tu_shenzhen_phase2_fgratio01_seeCLS/last_epoch_20.pth
TH=0.1

for ADP in tent eata sar; do
  echo "========== PHASE 3 [$ADP] on Montgomery ========== $(date)"
  python adapt/test_tta.py --exp_name "exp_shenzhen_mont_phase3_${ADP}_th01" --adapter "$ADP" \
      --pretrain "$CKPT2" --data montgomery \
      --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold "$TH" \
      --lambda_att 0 --lambda_corr 0 --lambda_dual 0 \
      --tta_steps 5 --trainable_affine_layers ln gn --no_visualize \
    || echo "[$ADP] FAILED"
done
echo "========== PHASE 3 ADAPTERS DONE ========== $(date)"
