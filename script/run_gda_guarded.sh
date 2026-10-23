#!/bin/bash
# GPU-guarded runner for global_descriptor_adaptor over modes x tracks.
# Default: source_only (= prep no-adapt baseline) + full (the method) for all 3 tracks.
# Override the grid with env vars, e.g.  MODES="source_only entropy_only global_only full" TRACKS="isic shenzhen tn3k"
cd /mnt/disk1/namnp/Exp-TransUNet
THRESH=${THRESH:-11000}
MODES=${MODES:-"source_only full"}
TRACKS=${TRACKS:-"isic shenzhen tn3k"}
for mode in $MODES; do
  for k in $TRACKS; do
    echo "[guard] $(date) waiting for >= ${THRESH}MB free GPU before $k/$mode ..."
    while true; do
      free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
      if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> $k/$mode $(date)"; break; fi
      sleep 60
    done
    bash script/run_gda_track.sh "$k" "$mode"
  done
done
echo "########## ALL_GDA_DONE ########## $(date)"
