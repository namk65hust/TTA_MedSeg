#!/bin/bash
# Chest X-ray lung seg: Shenzhen (source) -> Montgomery (target). Grayscale->3ch.
#   P1: vanilla TransUNet on Shenzhen (100 ep)
#   P1-noadapt: vanilla phase-1 on Montgomery (early cross-domain signal)
#   P2: multi-task fine-tune on Shenzhen, fg_ratio@0.30 blindCLS (20 ep)
#   P2-noadapt: multi-task phase-2 on Montgomery
# Montgomery is 2D CXR (no volumes) -> standard 2D eval (no --eval_3d).
set -e
set -o pipefail
cd /mnt/disk1/namnp/Exp-TransUNet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

P1=transunet_shenzhen_stage1
P2=tu_shenzhen_phase2_fgratio03_blindCLS
P3=exp_shenzhen_mont_phase3

echo "############ PHASE 1: TransUNet on Shenzhen (100 ep) ############ $(date)"
python train_transunet.py --exp_name $P1 --data shenzhen --epoch 100 --save_interval 50 --num_workers 8
CKPT1=history/$P1/last_epoch_100.pth
echo "PHASE 1 done. checkpoint=$CKPT1  $(date)"; ls -la "$CKPT1"

echo "############ PHASE 1-noadapt on Montgomery ############ $(date)"
python adapt/test_tta.py --exp_name ${P3}_noadapt_phase1 --adapter noadapt_phase1 \
    --checkpoint "$CKPT1" --data montgomery --no_visualize

echo "############ PHASE 2: MT fine-tune on Shenzhen (fg_ratio@0.30, blindCLS, 20 ep) ############ $(date)"
python train_transunet_phase2.py --exp_name $P2 --data shenzhen --stage1_pth "$CKPT1" \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.3 \
    --cls_weight 0.5 --base_lr 1e-5 \
    --train_mode_params full --cls_attention_mode cls_reads_patches \
    --epoch 20 --save_interval 2 --num_workers 8
CKPT2=$(ls -t history/*/$P2/last_epoch_20.pth 2>/dev/null | head -1)
echo "PHASE 2 done. checkpoint=$CKPT2  $(date)"; ls -la "$CKPT2"

echo "############ PHASE 2-noadapt on Montgomery ############ $(date)"
python adapt/test_tta.py --exp_name ${P3}_noadapt_phase2 --adapter noadapt_phase2 \
    --pretrain "$CKPT2" --data montgomery \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.3 --no_visualize

echo "############ CXR PIPELINE COMPLETE ############ $(date)"
