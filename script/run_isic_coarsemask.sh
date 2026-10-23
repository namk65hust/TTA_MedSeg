#!/bin/bash
# coarse_mask Phase-2 on ISIC (seeCLS, cls_weight 0.5), then compare on PH2:
# phase1-noadapt vs phase2-noadapt(coarse_mask) vs phase2-noadapt(fg_ratio, existing).
set -o pipefail
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
P1=history/transunet_isic_stage1/last_epoch_101.pth
FGR=history/6_29/tu_phase2_fgratio_seeCLS_lr1e5_clsw0p5/last_epoch_20.pth
P2=tu_isic_phase2_coarsemask_seeCLS

echo "########## PHASE 2 (coarse_mask, seeCLS, 20 ep) on ISIC ########## $(date)"
python train_transunet_phase2.py --exp_name "$P2" --data isic --stage1_pth "$P1" \
    --cls_label_source coarse_mask --cls_weight 0.5 --base_lr 1e-5 \
    --train_mode_params full --cls_attention_mode full \
    --epoch 20 --save_interval 20 --num_workers 8
CKPT2=$(ls -t history/*/"$P2"/last_epoch_20.pth 2>/dev/null | head -1)
echo "phase2 coarse ckpt=$CKPT2"

echo "########## PHASE 1-noadapt on PH2 ########## $(date)"
python adapt/test_tta.py --exp_name exp_isic_ph2_noadapt_phase1 --adapter noadapt_phase1 \
    --checkpoint "$P1" --data ph2 --ph2_test --no_visualize

echo "########## PHASE 2-noadapt (coarse_mask) on PH2 ########## $(date)"
python adapt/test_tta.py --exp_name exp_isic_ph2_p2noadapt_coarsemask --adapter noadapt_phase2 \
    --pretrain "$CKPT2" --data ph2 --ph2_test --cls_label_source coarse_mask --no_visualize

echo "########## PHASE 2-noadapt (fg_ratio, existing) on PH2 ########## $(date)"
python adapt/test_tta.py --exp_name exp_isic_ph2_p2noadapt_fgratio --adapter noadapt_phase2 \
    --pretrain "$FGR" --data ph2 --ph2_test \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.5 --no_visualize

echo "########## ISIC COARSEMASK RUN DONE ########## $(date)"
