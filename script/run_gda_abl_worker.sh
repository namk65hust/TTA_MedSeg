#!/bin/bash
# Work-queue worker for the gated-GDA ablation. Pulls jobs from gda_abl_jobs.txt (atomic mkdir-claim),
# runs each via run_gda_abl.sh. A shared launch-lock + per-job memory guard serialize launches so
# concurrent workers never race GPU memory (staggered ramp). Safe on a shared/contended GPU.
# usage: bash script/run_gda_abl_worker.sh <worker_id>
WID=$1
cd /mnt/disk1/namnp/Exp-TransUNet
SP=/tmp/claude-1000/-home-vaipe-namnp-Exp-TransUNet/51d30724-ae2c-4c54-9a59-a6f7cf3ece76/scratchpad
JOBS=$SP/gda_abl_jobs.txt
CLAIM=$SP/.gda_claims; mkdir -p "$CLAIM"
LLOCK=$SP/.gda_launchlock

llock_acquire(){ while ! mkdir "$LLOCK" 2>/dev/null; do sleep 5; done; }
llock_release(){ rmdir "$LLOCK" 2>/dev/null; }
thresh_for(){ case "$1" in train_prep_*) echo 11000;; bs4) echo 13000;; bs2) echo 9000;; m8) echo 8000;; *) echo 7000;; esac; }
gpu_free(){ nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

echo "[w$WID] start $(date)"
while true; do
  claimed=""
  while IFS= read -r line; do
    line="${line%%#*}"; line="$(echo $line)"; [ -z "$line" ] && continue
    track=$(echo "$line" | awk '{print $1}'); job=$(echo "$line" | awk '{print $2}')
    [ -z "$track" ] || [ -z "$job" ] && continue
    if mkdir "$CLAIM/${track}_${job}" 2>/dev/null; then claimed="$track $job"; break; fi
  done < "$JOBS"
  [ -z "$claimed" ] && { echo "[w$WID] queue empty, exit $(date)"; break; }
  track=$(echo "$claimed" | awk '{print $1}'); job=$(echo "$claimed" | awk '{print $2}')
  TH=$(thresh_for "$job")
  echo "[w$WID] === claim $track $job (need ${TH}MB) $(date) ==="
  # hold the launch-lock while waiting for memory + during the first 75s of ramp
  llock_acquire
  n=0; while [ "$(gpu_free)" -lt "$TH" ]; do echo "[w$WID] wait mem for $track $job: free=$(gpu_free)MB<${TH} (${n}m)"; sleep 30; n=$((n+1)); done
  THRESH=1 bash script/run_gda_abl.sh "$track" "$job" > "$SP/log_${track}_${job}.log" 2>&1 &
  jpid=$!
  sleep 75
  llock_release
  wait $jpid; rc=$?
  echo "[w$WID] === done $track $job rc=$rc $(date) ==="
done
