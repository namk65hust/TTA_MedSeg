#!/bin/bash
# Tent phase-3 lambda_mask x lambda_cls grid on Montgomery.
# Fixed: CORR_FG_WEIGHT=0.5, lambda_corr=10, lambda_att=0, lambda_dual=0, tta_steps 5, ln+gn.
# Args are "mask,cls" pairs. best phase-2 ckpt (seeCLS th0.1 clsw0.5).
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CORR_FG_WEIGHT=0.5
CKPT2=history/7_5/tu_shenzhen_phase2_fgratio01_seeCLS/last_epoch_20.pth

for PAIR in "$@"; do
  M=${PAIR%,*}; C=${PAIR#*,}
  echo "========== tent mask=$M cls=$C (corr=10, fgw=0.5) ========== $(date)"
  python adapt/test_tta.py --exp_name "exp_shenzhen_mont_phase3_tent_grid_m${M}_c${C}" --adapter tent \
      --pretrain "$CKPT2" --data montgomery \
      --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.1 \
      --lambda_mask "$M" --lambda_cls "$C" --lambda_att 0 --lambda_corr 10 --lambda_dual 0 \
      --tta_steps 5 --trainable_affine_layers ln gn --no_visualize --num_workers 2 \
    || echo "[m$M c$C] FAILED"
done
echo "========== GRID DONE for: $@ ========== $(date)"
