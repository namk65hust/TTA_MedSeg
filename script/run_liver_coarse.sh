#!/bin/bash
# coarse_mask Phase-2 on LiTS (grayscale), then 3D-volumetric comparison on 3D-IRCADb:
# phase1-noadapt vs phase2-noadapt(coarse_mask) vs phase2-noadapt(fg_ratio@0.15, existing).
# Uses --eval_3d (full volume -> per-patient 3D Dice + HD95), the meaningful liver metric.
set -o pipefail
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
P1=history/transunet_lits_stage1_gray/last_epoch_50.pth
FGR=history/7_5/tu_lits_phase2_fgratio015_blindCLS_gray/last_epoch_10.pth
P2=tu_lits_phase2_coarsemask_gray

echo "########## PHASE 2 coarse_mask on LiTS (seeCLS, 10 ep) ########## $(date)"
python train_transunet_phase2.py --exp_name "$P2" --data lits --stage1_pth "$P1" \
    --cls_label_source coarse_mask --cls_weight 0.5 --base_lr 1e-5 \
    --train_mode_params full --cls_attention_mode full \
    --epoch 10 --save_interval 10 --num_workers 8
CKPT2=$(ls -t history/*/"$P2"/last_epoch_10.pth 2>/dev/null | head -1)
echo "phase2 coarse ckpt=$CKPT2"

echo "########## phase1-noadapt (3D) on 3D-IRCADb ########## $(date)"
python adapt/test_tta.py --exp_name lits_ircad_coarse_noadapt_phase1 --adapter noadapt_phase1 \
    --checkpoint "$P1" --data 3d-ircadb --eval_3d --no_visualize

echo "########## phase2-noadapt coarse_mask (3D) on 3D-IRCADb ########## $(date)"
python adapt/test_tta.py --exp_name lits_ircad_p2noadapt_coarse --adapter noadapt_phase2 \
    --pretrain "$CKPT2" --data 3d-ircadb --cls_label_source coarse_mask --eval_3d --no_visualize

echo "########## phase2-noadapt fg_ratio@0.15 (existing, 3D) on 3D-IRCADb ########## $(date)"
python adapt/test_tta.py --exp_name lits_ircad_p2noadapt_fgratio --adapter noadapt_phase2 \
    --pretrain "$FGR" --data 3d-ircadb \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.15 --eval_3d --no_visualize

echo "########## LIVER COARSE DONE ########## $(date)"
