#!/bin/bash
# GPU-guarded sequential runner for the preparation-phase training over the 3 tracks
# isic->ph2, shenzhen->montgomery, tn3k->ddti (50 epochs each).
cd /mnt/disk1/namnp/Exp-TransUNet
THRESH=${THRESH:-11000}   # MB free required before starting a track
for k in isic shenzhen tn3k; do
  echo "[guard] $(date) waiting for >= ${THRESH}MB free GPU before $k ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> launching $k $(date)"; break; fi
    sleep 60
  done
  bash script/run_prep_track.sh "$k"
done
echo "########## ALL_PREP_DONE ########## $(date)"
