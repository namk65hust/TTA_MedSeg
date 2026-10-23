#!/bin/bash
# LiTS -> 3D-IRCADb no-adaptation evaluation plus a seeCLS phase-2 run.
# Expected first step:
#   bash script/run_lits_phase1_phase2.sh
# Then run:
#   bash script/run_lits_noadapt_seecls_eval.sh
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
P2_BLIND_DATE="${P2_BLIND_DATE:-7_7}"
P1="transunet_lits_${LITS_MASK}_stage1_ew${LITS_EMPTY_WEIGHT}"
P2_BLIND="tu_lits_${LITS_MASK}_phase2_fgratio015_blindCLS_ew${LITS_EMPTY_WEIGHT}"
P2_SEE="tu_lits_${LITS_MASK}_phase2_fgratio015_seeCLS_ew${LITS_EMPTY_WEIGHT}"
P3="exp_lits_${LITS_MASK}_ircad_noadapt_ew${LITS_EMPTY_WEIGHT}"

CKPT1="${CKPT1:-history/${P1}/last_epoch_${P1_EPOCHS}.pth}"
CKPT2_BLIND="${CKPT2_BLIND:-history/${P2_BLIND_DATE}/${P2_BLIND}/last_epoch_${P2_EPOCHS}.pth}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

echo "Using GPU: ${GPU_ID}"
echo "LiTS root: ${LITS_ROOT}"
echo "LiTS mask target: ${LITS_MASK}"
echo "LiTS empty-slice weight: ${LITS_EMPTY_WEIGHT}"
echo "Phase-1 checkpoint: ${CKPT1}"
echo "Phase-2 blindCLS checkpoint: ${CKPT2_BLIND}"

if [ ! -f "${CKPT1}" ]; then
  echo "Missing phase-1 checkpoint: ${CKPT1}" >&2
  echo "Run script/run_lits_phase1_phase2.sh first or set CKPT1=/path/to/checkpoint." >&2
  exit 1
fi
if [ ! -f "${CKPT2_BLIND}" ]; then
  echo "Missing phase-2 blindCLS checkpoint: ${CKPT2_BLIND}" >&2
  echo "Run script/run_lits_phase1_phase2.sh first or set CKPT2_BLIND=/path/to/checkpoint." >&2
  exit 1
fi

echo
echo "############ TEST: phase1 noadapt on 3D-IRCADb ############ $(date)"
python adapt/test_tta.py \
  --exp_name "${P3}_phase1" \
  --adapter noadapt_phase1 \
  --checkpoint "${CKPT1}" \
  --data 3d-ircadb \
  --eval_3d \
  --no_visualize

echo
echo "############ TEST: phase2 blindCLS noadapt on 3D-IRCADb ############ $(date)"
python adapt/test_tta.py \
  --exp_name "${P3}_phase2_blindCLS" \
  --adapter noadapt_phase2 \
  --pretrain "${CKPT2_BLIND}" \
  --data 3d-ircadb \
  --cls_label_source heuristic \
  --cls_heuristic fg_ratio \
  --cls_heuristic_threshold 0.15 \
  --eval_3d \
  --no_visualize

echo
echo "############ PHASE 2: train seeCLS on LiTS ############ $(date)"
python train_transunet_phase2.py \
  --exp_name "${P2_SEE}" \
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
  --cls_attention_mode full \
  --epoch "${P2_EPOCHS}" \
  --save_interval 2 \
  --num_workers "${NUM_WORKERS}"

CKPT2_SEE=$(ls -t history/*/"${P2_SEE}"/last_epoch_${P2_EPOCHS}.pth 2>/dev/null | head -1)
echo "Phase-2 seeCLS checkpoint: ${CKPT2_SEE}"
if [ ! -f "${CKPT2_SEE}" ]; then
  echo "Missing phase-2 seeCLS checkpoint: ${CKPT2_SEE}" >&2
  exit 1
fi
ls -la "${CKPT2_SEE}"

echo
echo "############ TEST: phase2 seeCLS noadapt on 3D-IRCADb ############ $(date)"
python adapt/test_tta.py \
  --exp_name "${P3}_phase2_seeCLS" \
  --adapter noadapt_phase2 \
  --pretrain "${CKPT2_SEE}" \
  --data 3d-ircadb \
  --cls_label_source heuristic \
  --cls_heuristic fg_ratio \
  --cls_heuristic_threshold 0.15 \
  --eval_3d \
  --no_visualize

echo
echo "LiTS noadapt evaluation + seeCLS phase 2 finished."
