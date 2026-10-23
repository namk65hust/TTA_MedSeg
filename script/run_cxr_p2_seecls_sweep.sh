#!/bin/bash
# Phase-2 seeCLS (cls_attention_mode=full) fg_ratio-threshold sweep on Shenzhen,
# then phase2-noadapt on Montgomery. Thresholds are passed as args, run sequentially.
# Runs on the single shared GPU (CUDA:0); launch two instances (different threshold
# lists) in tmux namnp1/namnp2 for parallelism. Continues on per-threshold failure.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
CKPT1=history/transunet_shenzhen_stage1/last_epoch_100.pth

for TH in "$@"; do
  TAG=$(echo "$TH" | tr -d '.')          # 0.1 -> 01
  P2=tu_shenzhen_phase2_fgratio${TAG}_seeCLS
  echo "========== [th=$TH] PHASE 2 seeCLS train ($P2) ========== $(date)"
  python train_transunet_phase2.py --exp_name "$P2" --data shenzhen --stage1_pth "$CKPT1" \
      --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold "$TH" \
      --cls_weight 0.5 --base_lr 1e-5 \
      --train_mode_params full --cls_attention_mode full \
      --epoch 20 --save_interval 20 --num_workers 4 \
    || { echo "[th=$TH] PHASE2 TRAIN FAILED"; continue; }
  CKPT2=$(ls -t history/*/"$P2"/last_epoch_20.pth 2>/dev/null | head -1)
  echo "[th=$TH] phase2 ckpt=$CKPT2"
  echo "========== [th=$TH] PHASE2-NOADAPT on Montgomery ========== $(date)"
  python adapt/test_tta.py --exp_name "exp_shenzhen_mont_p2noadapt_seeCLS_${TAG}" --adapter noadapt_phase2 \
      --pretrain "$CKPT2" --data montgomery \
      --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold "$TH" --no_visualize \
    || echo "[th=$TH] PHASE2-NOADAPT FAILED"
done
echo "========== SWEEP DONE for: $@ ========== $(date)"
