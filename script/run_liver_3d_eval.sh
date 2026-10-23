#!/bin/bash
# 3D VOLUMETRIC evaluation on 3D-IRCADb (full volume, slice-by-slice, stacked
# per patient -> 3D Dice + HD95). Reuses the existing GRAYSCALE checkpoints
# (no retrain). Patient/z-order from tumor_masks/<patient>/ global indices.
set -e
set -o pipefail
cd /mnt/disk1/namnp/Exp-TransUNet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

CKPT1=history/transunet_lits_stage1_gray/last_epoch_50.pth
CKPT2=history/7_5/tu_lits_phase2_fgratio015_blindCLS_gray/last_epoch_10.pth
P=exp_lits_ircad_3d

echo "################ phase1-noadapt (3D, full volume) ################ $(date)"
python adapt/test_tta.py --exp_name ${P}_noadapt_phase1 --adapter noadapt_phase1 \
    --checkpoint "$CKPT1" --data 3d-ircadb --eval_3d --no_visualize

echo "################ phase2-noadapt (3D, full volume) ################ $(date)"
python adapt/test_tta.py --exp_name ${P}_noadapt_phase2 --adapter noadapt_phase2 \
    --pretrain "$CKPT2" --data 3d-ircadb --eval_3d --no_visualize \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.15

echo "################ phase3-tent (3D, full volume) ################ $(date)"
python adapt/test_tta.py --exp_name ${P}_tent --adapter tent \
    --pretrain "$CKPT2" --data 3d-ircadb --eval_3d --no_visualize \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold 0.15 \
    --lambda_att 0 --lambda_corr 0 --lambda_dual 0 \
    --tta_steps 5 --trainable_affine_layers ln gn

echo "################ 3D EVAL COMPLETE ################ $(date)"
