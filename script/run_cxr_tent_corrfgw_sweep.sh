#!/bin/bash
# Tent phase-3 CORR_FG_WEIGHT sweep on Montgomery. lambda_corr=10 fixed;
# mask=2, cls=5, att=0, dual=0. CORR_FG_WEIGHT (env var, foreground vs background
# weighting inside the correlation loss) passed as args. best phase-2 ckpt.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
CKPT2=history/7_5/tu_shenzhen_phase2_fgratio01_seeCLS/last_epoch_20.pth

for W in "$@"; do
  TAG=$(echo "$W" | tr '.' 'p')          # 0.3 -> 0p3
  echo "========== tent CORR_FG_WEIGHT=$W (lambda_corr=10, mask2 cls5) ========== $(date)"
  CORR_FG_WEIGHT="$W" python adapt/test_tta.py --exp_name "exp_shenzhen_mont_phase3_tent_corrfgw${TAG}" --adapter tent \
      --pretrain "$CKPT2" --data montgomery \
      --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.1 \
      --lambda_mask 2.0 --lambda_cls 5.0 --lambda_att 0 --lambda_corr 10 --lambda_dual 0 \
      --tta_steps 5 --trainable_affine_layers ln gn --no_visualize \
    || echo "[fgw=$W] FAILED"
done
echo "========== CFW SWEEP DONE for: $@ ========== $(date)"
