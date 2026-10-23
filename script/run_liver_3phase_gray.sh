#!/bin/bash
# LiTS -> 3D-IRCADb, GRAYSCALE-matched preprocessing (both datasets loaded as
# single-window grayscale replicated to 3 channels, matching the benchmark's
# convert('L')). Fixes the color(LiTS)-vs-gray(IRCAD) domain gap that collapsed
# the first run to ~0.015 target Dice.
#   P1: vanilla TransUNet on LiTS (50 ep)
#   P1-noadapt: early cross-domain eval on 3D-IRCADb
#   P2: multi-task fine-tune on LiTS, fg_ratio@0.15 blindCLS (10 ep)
#   P3a/P3b: noadapt-phase2 + Tent TTA on 3D-IRCADb (liver-only eval)
set -e
set -o pipefail
cd /mnt/disk1/namnp/Exp-TransUNet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

P1=transunet_lits_stage1_gray
P2=tu_lits_phase2_fgratio015_blindCLS_gray
P3=exp_lits_ircad_phase3_gray

echo "############ PHASE 1: train TransUNet on LiTS grayscale (50 ep) ############ $(date)"
python train_transunet.py --exp_name $P1 --data lits --epoch 50 --save_interval 25 --num_workers 8
CKPT1=history/$P1/last_epoch_50.pth
echo "PHASE 1 done. checkpoint=$CKPT1  $(date)"; ls -la "$CKPT1"

echo "############ PHASE 1-noadapt: vanilla phase-1 on 3D-IRCADb (early signal) ############ $(date)"
python adapt/test_tta.py --exp_name ${P3}_noadapt_phase1 --adapter noadapt_phase1 \
    --checkpoint "$CKPT1" --data 3d-ircadb --no_visualize

echo "############ PHASE 2: multi-task fine-tune (fg_ratio@0.15, blindCLS, 10 ep) ############ $(date)"
python train_transunet_phase2.py --exp_name $P2 --data lits --stage1_pth "$CKPT1" \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.15 \
    --cls_weight 0.5 --base_lr 1e-5 \
    --train_mode_params full --cls_attention_mode cls_reads_patches \
    --epoch 10 --save_interval 2 --num_workers 8
CKPT2=$(ls -t history/*/$P2/last_epoch_10.pth 2>/dev/null | head -1)
echo "PHASE 2 done. checkpoint=$CKPT2  $(date)"; ls -la "$CKPT2"

echo "############ PHASE 3a: noadapt phase-2 baseline on 3D-IRCADb ############ $(date)"
python adapt/test_tta.py --exp_name ${P3}_noadapt_phase2 --adapter noadapt_phase2 \
    --pretrain "$CKPT2" --data 3d-ircadb \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.15 --no_visualize

echo "############ PHASE 3b: Tent TTA on 3D-IRCADb ############ $(date)"
python adapt/test_tta.py --exp_name ${P3}_tent --adapter tent \
    --pretrain "$CKPT2" --data 3d-ircadb \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.15 \
    --lambda_att 0 --lambda_corr 0 --lambda_dual 0 \
    --tta_steps 5 --trainable_affine_layers ln gn --no_visualize

echo "############ ALL PHASES COMPLETE (gray) ############ $(date)"
