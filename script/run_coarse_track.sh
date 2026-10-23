#!/bin/bash
# coarse_mask Phase-2 for one source->target track, then compare on target:
# phase1-noadapt vs phase2-noadapt(coarse_mask) vs phase2-noadapt(fg_ratio, existing).
# args: SRC TGT P1CKPT PREFIX FGR_CKPT FGR_THR
SRC=$1; TGT=$2; P1=$3; PREFIX=$4; FGR=$5; FTHR=$6
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
P2=${PREFIX}_phase2_coarsemask

echo "########## [$PREFIX] PHASE 2 coarse_mask train on $SRC ########## $(date)"
python train_transunet_phase2.py --exp_name "$P2" --data "$SRC" --stage1_pth "$P1" \
    --cls_label_source coarse_mask --cls_weight 0.5 --base_lr 1e-5 \
    --train_mode_params full --cls_attention_mode full \
    --epoch 20 --save_interval 20 --num_workers 6
CKPT2=$(ls -t history/*/"$P2"/last_epoch_20.pth 2>/dev/null | head -1)
echo "[$PREFIX] phase2 coarse ckpt=$CKPT2"

echo "########## [$PREFIX] phase1-noadapt on $TGT ########## $(date)"
python adapt/test_tta.py --exp_name "${PREFIX}_noadapt_phase1" --adapter noadapt_phase1 \
    --checkpoint "$P1" --data "$TGT" --no_visualize || echo "[$PREFIX] p1 FAILED"

echo "########## [$PREFIX] phase2-noadapt coarse_mask on $TGT ########## $(date)"
python adapt/test_tta.py --exp_name "${PREFIX}_p2noadapt_coarse" --adapter noadapt_phase2 \
    --pretrain "$CKPT2" --data "$TGT" --cls_label_source coarse_mask --no_visualize || echo "[$PREFIX] p2coarse FAILED"

echo "########## [$PREFIX] phase2-noadapt fg_ratio(existing) on $TGT ########## $(date)"
python adapt/test_tta.py --exp_name "${PREFIX}_p2noadapt_fgratio" --adapter noadapt_phase2 \
    --pretrain "$FGR" --data "$TGT" \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold "$FTHR" --no_visualize || echo "[$PREFIX] p2fgr FAILED"

echo "########## TRACK_DONE $PREFIX ########## $(date)"
