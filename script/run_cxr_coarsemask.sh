#!/bin/bash
# Phase-2 with coarse_mask CLS pseudo-label on Shenzhen (seeCLS, cls_weight 0.5),
# then phase1-noadapt + phase2-noadapt on Montgomery for comparison.
set -o pipefail
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
CKPT1=history/transunet_shenzhen_stage1/last_epoch_100.pth
P2=tu_shenzhen_phase2_coarsemask_seeCLS

echo "########## PHASE 2 (coarse_mask, seeCLS, 20 ep) ########## $(date)"
python train_transunet_phase2.py --exp_name "$P2" --data shenzhen --stage1_pth "$CKPT1" \
    --cls_label_source coarse_mask --cls_weight 0.5 --base_lr 1e-5 \
    --train_mode_params full --cls_attention_mode full \
    --epoch 20 --save_interval 20 --num_workers 8
CKPT2=$(ls -t history/*/"$P2"/last_epoch_20.pth 2>/dev/null | head -1)
echo "phase2 ckpt=$CKPT2"

echo "########## PHASE 1-noadapt on Montgomery ########## $(date)"
python adapt/test_tta.py --exp_name exp_shenzhen_mont_noadapt_phase1 --adapter noadapt_phase1 \
    --checkpoint "$CKPT1" --data montgomery --no_visualize

echo "########## PHASE 2-noadapt (coarse_mask) on Montgomery ########## $(date)"
python adapt/test_tta.py --exp_name exp_shenzhen_mont_p2noadapt_coarsemask --adapter noadapt_phase2 \
    --pretrain "$CKPT2" --data montgomery --cls_label_source coarse_mask --no_visualize

echo "########## COARSEMASK RUN DONE ########## $(date)"
