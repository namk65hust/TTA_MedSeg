#!/bin/bash
# LiTS phase 1 + phase 2 training.
# Usage:
#   bash script/run_lits_phase1_phase2.sh
# Optional:
#   GPU_ID=0 LITS_MASK=tumor LITS_EMPTY_WEIGHT=0.25 LITS_ROOT=/path/to/LITS bash script/run_lits_phase1_phase2.sh
set -e
set -o pipefail

cd /mnt/disk1/namnp/Exp-TransUNet

GPU_ID="${GPU_ID:-0}"
LITS_ROOT="${LITS_ROOT:-/mnt/disk1/namnp/GSTransUNet/LITS}"
LITS_MASK="${LITS_MASK:-liver}"
LITS_EMPTY_WEIGHT="${LITS_EMPTY_WEIGHT:-0.5}"
LITS_EMPTY_FRAC="${LITS_EMPTY_FRAC:-0.2}"
LITS_VAL_MOD="${LITS_VAL_MOD:-10}"
NUM_WORKERS="${NUM_WORKERS:-8}"

P1_EPOCHS="${P1_EPOCHS:-101}"
P2_EPOCHS="${P2_EPOCHS:-20}"
P1="transunet_lits_${LITS_MASK}_stage1_ew${LITS_EMPTY_WEIGHT}"
P2="tu_lits_${LITS_MASK}_phase2_fgratio015_blindCLS_ew${LITS_EMPTY_WEIGHT}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

echo "Using GPU: ${GPU_ID}"
echo "LiTS root: ${LITS_ROOT}"
echo "LiTS mask target: ${LITS_MASK}"
echo "LiTS empty-slice weight: ${LITS_EMPTY_WEIGHT}"
echo "LiTS empty fraction: ${LITS_EMPTY_FRAC}"
echo "LiTS val modulo: ${LITS_VAL_MOD}"

echo
echo "############ PHASE 1: train TransUNet on LiTS ############ $(date)"
python train_transunet.py \
  --exp_name "${P1}" \
  --data lits \
  --lits_root "${LITS_ROOT}" \
  --lits_mask "${LITS_MASK}" \
  --lits_empty_weight "${LITS_EMPTY_WEIGHT}" \
  --lits_empty_frac "${LITS_EMPTY_FRAC}" \
  --lits_val_mod "${LITS_VAL_MOD}" \
  --epoch "${P1_EPOCHS}" \
  --save_interval 25 \
  --num_workers "${NUM_WORKERS}"

CKPT1="history/${P1}/last_epoch_${P1_EPOCHS}.pth"
echo "PHASE 1 done. checkpoint=${CKPT1}  $(date)"
ls -la "${CKPT1}"

echo
echo "############ PHASE 2: multi-task fine-tune on LiTS ############ $(date)"
python train_transunet_phase2.py \
  --exp_name "${P2}" \
  --data lits \
  --lits_root "${LITS_ROOT}" \
  --lits_mask "${LITS_MASK}" \
  --lits_empty_weight "${LITS_EMPTY_WEIGHT}" \
  --lits_empty_frac "${LITS_EMPTY_FRAC}" \
  --lits_val_mod "${LITS_VAL_MOD}" \
  --stage1_pth "${CKPT1}" \
  --cls_label_source heuristic \
  --cls_heuristic fg_ratio \
  --cls_heuristic_threshold 0.15 \
  --cls_weight 0.5 \
  --base_lr 1e-5 \
  --train_mode_params full \
  --cls_attention_mode cls_reads_patches \
  --epoch "${P2_EPOCHS}" \
  --save_interval 2 \
  --num_workers "${NUM_WORKERS}"

CKPT2=$(ls -t history/*/"${P2}"/last_epoch_${P2_EPOCHS}.pth 2>/dev/null | head -1)
echo "PHASE 2 done. checkpoint=${CKPT2}  $(date)"
ls -la "${CKPT2}"

echo
echo "LiTS phase 1 + phase 2 finished."
