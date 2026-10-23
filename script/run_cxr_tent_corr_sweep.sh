#!/bin/bash
# Tent phase-3 lambda_corr sweep on Montgomery (best phase-2 ckpt seeCLS th0.1 clsw0.5).
# lambda_mask=1, lambda_cls=1 fixed; lambda_corr passed as args; att/dual=0.
# lambda_corr=0.0 == baseline tent. tta_steps 5, ln+gn.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
CKPT2=history/7_5/tu_shenzhen_phase2_fgratio01_seeCLS/last_epoch_20.pth

for LC in "$@"; do
  TAG=$(echo "$LC" | tr '.' 'p')          # 0.5 -> 0p5
  echo "========== tent lambda_corr=$LC ========== $(date)"
  python adapt/test_tta.py --exp_name "exp_shenzhen_mont_phase3_tent_corr${TAG}" --adapter tent \
      --pretrain "$CKPT2" --data montgomery \
      --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.1 \
      --lambda_mask 1.0 --lambda_cls 1.0 --lambda_att 0 --lambda_corr "$LC" --lambda_dual 0 \
      --tta_steps 5 --trainable_affine_layers ln gn --no_visualize \
    || echo "[corr=$LC] FAILED"
done
echo "========== CORR SWEEP DONE for: $@ ========== $(date)"
