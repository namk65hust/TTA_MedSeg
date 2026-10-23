#!/bin/bash
# GPU-guarded sequential runner for the DeTTA phase-1 baseline over all 5 tracks.
# Each track = DeY-Net denoising training on the source + DeTTA eval on the target.
cd /mnt/disk1/namnp/Exp-TransUNet
THRESH=${THRESH:-10500}   # MB free required before starting a track
for k in shenzhen crag isic tn3k lits; do
  echo "[guard] $(date) waiting for >= ${THRESH}MB free GPU before $k ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> launching $k $(date)"; break; fi
    sleep 60
  done
  bash script/run_detta_p1_track.sh "$k"
done
echo "########## ALL_DETTA_P1_DONE ########## $(date)"
