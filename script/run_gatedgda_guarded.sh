#!/bin/bash
# GPU-guarded runner for gated_global_descriptor_adaptor over modes x tracks.
# Default: full (the method) for all 3 tracks. Override with env, e.g.
#   MODES="source_only entropy_only ungated_global gated_global full" TRACKS="isic shenzhen tn3k"
cd /mnt/disk1/namnp/Exp-TransUNet
THRESH=${THRESH:-11000}
MODES=${MODES:-"full"}
TRACKS=${TRACKS:-"isic shenzhen tn3k"}
for mode in $MODES; do
  for k in $TRACKS; do
    echo "[guard] $(date) waiting for >= ${THRESH}MB free GPU before $k/$mode ..."
    while true; do
      free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
      if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> $k/$mode $(date)"; break; fi
      sleep 60
    done
    bash script/run_gatedgda_track.sh "$k" "$mode"
  done
done
echo "########## ALL_GGDA_DONE ########## $(date)"
