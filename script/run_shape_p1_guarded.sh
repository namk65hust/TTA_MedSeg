#!/bin/bash
# GPU-guarded sequential runner for the PHASE-1 shape_moment baseline over all 5 tracks.
cd /mnt/disk1/namnp/Exp-TransUNet
THRESH=${THRESH:-10000}
for k in shenzhen crag isic tn3k lits; do
  echo "[guard] $(date) waiting for >= ${THRESH}MB free GPU before $k ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> $k $(date)"; break; fi
    sleep 60
  done
  bash script/run_shape_p1_track.sh "$k"
done
echo "########## ALL_SHAPE_P1_DONE ########## $(date)"
