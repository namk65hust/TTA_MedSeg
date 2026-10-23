#!/bin/bash
# Tent phase-3 grid worker. Args are "fgw,mask,cls" triples. lambda_corr=10 fixed,
# att=0, dual=0, tta_steps 5, ln+gn. CORR_FG_WEIGHT set per-triple. best phase-2 ckpt.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
CKPT2=history/7_5/tu_shenzhen_phase2_fgratio01_seeCLS/last_epoch_20.pth

for T in "$@"; do
  IFS=',' read -r FGW M C <<< "$T"
  FGWTAG=$(echo "$FGW" | tr '.' 'p')
  echo "========== tent fgw=$FGW mask=$M cls=$C (corr=10) ========== $(date)"
  CORR_FG_WEIGHT="$FGW" python adapt/test_tta.py \
      --exp_name "exp_shenzhen_mont_phase3_tent_grid_fgw${FGWTAG}_m${M}_c${C}" --adapter tent \
      --pretrain "$CKPT2" --data montgomery \
      --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.1 \
      --lambda_mask "$M" --lambda_cls "$C" --lambda_att 0 --lambda_corr 10 --lambda_dual 0 \
      --tta_steps 5 --trainable_affine_layers ln gn --no_visualize --num_workers 2 \
    || echo "[fgw$FGW m$M c$C] FAILED"
done
echo "========== GRID2 DONE ($# jobs) ========== $(date)"
