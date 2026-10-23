#!/bin/bash
# Run the shape_moment adapter on all 5 tracks SEQUENTIALLY, each gated on enough
# free GPU (coexists with other users' jobs; never runs 2 of ours at once).
cd /mnt/disk1/namnp/Exp-TransUNet
THRESH=${THRESH:-10500}   # MB free required before starting a track
for k in shenzhen crag isic tn3k lits; do
  echo "[guard] $(date) waiting for >= ${THRESH}MB free GPU before $k ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> launching $k $(date)"; break; fi
    sleep 60
  done
  bash script/run_shape_adapt_track.sh "$k"
done
echo "########## ALL_SHAPE_DONE ########## $(date)"
