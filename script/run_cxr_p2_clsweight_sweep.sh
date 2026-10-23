#!/bin/bash
# Phase-2 cls_weight sweep on Shenzhen (seeCLS, fg_ratio@0.3 fixed), then
# phase2-noadapt on Montgomery. cls_weight values passed as args, run sequentially.
# Launch two instances (different value lists) in tmux namnp1/namnp2. Shared GPU.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
CKPT1=history/transunet_shenzhen_stage1/last_epoch_100.pth
TH=${TH:-0.3}                             # override via env: TH=0.1 bash ...
THTAG=$(echo "$TH" | tr -d '.')

for CW in "$@"; do
  TAG=$(echo "$CW" | tr -d '.')          # 0.1 -> 01
  P2=tu_shenzhen_phase2_seeCLS_th${THTAG}_clsw${TAG}
  echo "========== [cls_weight=$CW] PHASE 2 seeCLS train ($P2) ========== $(date)"
  python train_transunet_phase2.py --exp_name "$P2" --data shenzhen --stage1_pth "$CKPT1" \
      --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold "$TH" \
      --cls_weight "$CW" --base_lr 1e-5 \
      --train_mode_params full --cls_attention_mode full \
      --epoch 20 --save_interval 20 --num_workers 4 \
    || { echo "[cw=$CW] PHASE2 TRAIN FAILED"; continue; }
  CKPT2=$(ls -t history/*/"$P2"/last_epoch_20.pth 2>/dev/null | head -1)
  echo "[cw=$CW] phase2 ckpt=$CKPT2"
  echo "========== [cls_weight=$CW] PHASE2-NOADAPT on Montgomery ========== $(date)"
  python adapt/test_tta.py --exp_name "exp_shenzhen_mont_p2noadapt_seeCLS_th${THTAG}_clsw${TAG}" --adapter noadapt_phase2 \
      --pretrain "$CKPT2" --data montgomery \
      --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold "$TH" --no_visualize \
    || echo "[cw=$CW] PHASE2-NOADAPT FAILED"
done
echo "========== CLSW SWEEP DONE for: $@ ========== $(date)"
