#!/bin/bash
# GPU-guarded runner for the PHASE-1-WARM-STARTED preparation runs over the 3 tracks
# isic->ph2, shenzhen->montgomery, tn3k->ddti (50 epochs each, init from phase-1 ckpt).
cd /mnt/disk1/namnp/Exp-TransUNet
THRESH=${THRESH:-10500}
for k in isic shenzhen tn3k; do
  echo "[guard] $(date) waiting for >= ${THRESH}MB free GPU before $k ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> launching $k $(date)"; break; fi
    sleep 60
  done
  bash script/run_prep_p1init_track.sh "$k"
done
echo "########## ALL_PREP_P1INIT_DONE ########## $(date)"
