#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Wait until a GPU has enough free memory, then run training.
# Usage examples:
#   bash wait_and_run_phase2_train.sh
#   GPU_ID=1 bash wait_and_run_phase2_train.sh
#   REQUIRED_FREE_MB=22000 CHECK_INTERVAL=60 bash wait_and_run_phase2_train.sh
# ============================================================

# GPU index as shown by nvidia-smi. Default: 0
GPU_ID="${GPU_ID:-0}"

# Required free GPU memory in MB before starting training.
# Adjust this based on your model/batch size. Default: 20000 MB.
REQUIRED_FREE_MB="${REQUIRED_FREE_MB:-20000}"

# Seconds between checks. Default: 30 seconds.
CHECK_INTERVAL="${CHECK_INTERVAL:-30}"

# Optional: max waiting time in seconds. 0 = wait forever.
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-0}"

EXP_NAME="${EXP_NAME:-tu_phase2_fgratio_seeCLS}"
STAGE1_PTH="${STAGE1_PTH:-/mnt/disk1/namnp/Exp-TransUNet/history/transunet_isic_stage1/last_epoch_101.pth}"

start_ts=$(date +%s)

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[ERROR] nvidia-smi not found. Please check NVIDIA driver/CUDA installation."
  exit 1
fi

get_free_mem_mb() {
  nvidia-smi \
    --query-gpu=memory.free \
    --format=csv,noheader,nounits \
    -i "${GPU_ID}" | head -n 1 | tr -d ' '
}

echo "[INFO] Waiting for GPU ${GPU_ID} to have at least ${REQUIRED_FREE_MB} MB free VRAM..."
echo "[INFO] Check interval: ${CHECK_INTERVAL}s"
echo "[INFO] Max wait: ${MAX_WAIT_SECONDS}s; 0 means wait forever"
echo

while true; do
  now_ts=$(date +%s)
  elapsed=$((now_ts - start_ts))

  if [[ "${MAX_WAIT_SECONDS}" -gt 0 && "${elapsed}" -ge "${MAX_WAIT_SECONDS}" ]]; then
    echo "[ERROR] Reached max wait time (${MAX_WAIT_SECONDS}s), but GPU ${GPU_ID} still does not have enough free memory."
    exit 1
  fi

  free_mb=$(get_free_mem_mb)

  if [[ -z "${free_mb}" ]]; then
    echo "[ERROR] Could not read free memory for GPU ${GPU_ID}."
    exit 1
  fi

  current_time=$(date '+%Y-%m-%d %H:%M:%S')
  echo "[${current_time}] GPU ${GPU_ID} free memory: ${free_mb} MB / required: ${REQUIRED_FREE_MB} MB"

  if [[ "${free_mb}" -ge "${REQUIRED_FREE_MB}" ]]; then
    echo
    echo "[INFO] GPU ${GPU_ID} has enough free memory. Starting training..."
    echo

    CUDA_VISIBLE_DEVICES="${GPU_ID}" python train_transunet_phase2.py \
      --exp_name "${EXP_NAME}" \
      --data isic \
      --stage1_pth "${STAGE1_PTH}" \
      --save_interval 1 \
      --cls_label_source heuristic \
      --cls_heuristic fg_ratio \
      --cls_heuristic_threshold 0.5 \
      --train_mode_params full \
      --cls_attention_mode full \
      --epoch 20

    exit $?
  fi

  sleep "${CHECK_INTERVAL}"
done
