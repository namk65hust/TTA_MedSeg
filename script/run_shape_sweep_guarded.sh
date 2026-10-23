#!/bin/bash
# GPU-guarded sequential runner for the shape_moment correlation-weight sweep
# ((1,1,0)/(1,1,5)/(1,1,10)) over all 5 tracks. Runs one track at a time; waits for
# enough free GPU before each so it coexists with other users' jobs.
cd /mnt/disk1/namnp/Exp-TransUNet
THRESH=${THRESH:-10000}
for k in shenzhen crag isic tn3k lits; do
  echo "[guard] $(date) waiting for >= ${THRESH}MB free GPU before $k ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> $k $(date)"; break; fi
    sleep 60
  done
  bash script/run_shape_sweep_track.sh "$k"
done
echo "########## ALL_SHAPE_SWEEP_DONE ########## $(date)"
