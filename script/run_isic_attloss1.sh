#!/bin/bash
# ISIC Phase-2 with the MT-TransUNet attended-region-consistency loss ON (--att_loss 1.0),
# otherwise canonical (fg_ratio seeCLS, cls_weight 0.5, thr 0.5). Then phase2-noadapt on PH2.
# Isolates the effect of the ARC loss vs the att_loss=0 baseline (PH2 Dice 0.9347).
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
P1=history/transunet_isic_stage1/last_epoch_101.pth
P2=tu_isic_phase2_fgratio_seeCLS_attloss1

echo "########## PHASE 2 ISIC (fg_ratio seeCLS, att_loss=1.0, 20 ep) ########## $(date)"
python train_transunet_phase2.py --exp_name "$P2" --data isic --stage1_pth "$P1" \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.5 \
    --cls_weight 0.5 --base_lr 1e-5 --att_loss 1.0 \
    --train_mode_params full --cls_attention_mode full \
    --epoch 20 --save_interval 20 --num_workers 6
CKPT2=$(ls -t history/*/"$P2"/last_epoch_20.pth 2>/dev/null | head -1)
echo "phase2 att_loss=1 ckpt=$CKPT2"

echo "########## phase2-noadapt on PH2 ########## $(date)"
python adapt/test_tta.py --exp_name exp_isic_ph2_p2noadapt_attloss1 --adapter noadapt_phase2 \
    --pretrain "$CKPT2" --data ph2 --ph2_test \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.5 --no_visualize

echo "########## ATTLOSS1_DONE ########## $(date)"
