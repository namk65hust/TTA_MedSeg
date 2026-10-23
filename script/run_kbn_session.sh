#!/bin/bash
# Run a sequence of keep-bn-stats grid configs sequentially, each behind a GPU guard.
# usage: run_kbn_session.sh "C G V A" "C G V A" ...
cd /mnt/disk1/namnp/Exp-TransUNet
THRESH=${THRESH:-5000}
for cfg in "$@"; do
  set -- $cfg
  echo "[guard] $(date) waiting for >= ${THRESH}MB free GPU before ($cfg) ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> ($cfg) $(date)"; break; fi
    sleep 30
  done
  bash script/run_ugda_isic_keepbn_grid.sh "$1" "$2" "$3" "$4"
done
echo "########## KBN_SESSION_DONE ########## $(date)"
