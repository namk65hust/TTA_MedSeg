#!/bin/bash
# Work-queue worker for the bs-compare sweep, TRY-AND-RETRY mode.
# Atomic-claims (method,bs) cells from bscmp_jobs.txt. For each cell it ATTEMPTS to launch into
# whatever memory is free now (aggressive floor); if the eval OOMs/crashes it waits then RETRIES,
# so the cell keeps trying until a free window lets it through. A shared launch-lock staggers
# launches so concurrent workers don't collide during ramp. Cells that OOM even on a mostly-free
# GPU eventually hit the retry cap and are marked GAVEUP_OOM (a real ">24GB" verdict, e.g. bs16).
# usage: bash script/run_bs_compare_worker.sh <worker_id>
WID=$1
cd /mnt/disk1/namnp/Exp-TransUNet
SP=/tmp/claude-1000/-home-vaipe-namnp-Exp-TransUNet/51d30724-ae2c-4c54-9a59-a6f7cf3ece76/scratchpad
JOBS=$SP/bscmp_jobs.txt
CLAIM=$SP/.bscmp_claims; mkdir -p "$CLAIM"
LLOCK=$SP/.bscmp_launchlock
MAXATT=40        # retry cap per cell
RETRY_WAIT=300   # seconds to wait after an OOM before retrying

llock_acquire(){ while ! mkdir "$LLOCK" 2>/dev/null; do sleep 5; done; }
llock_release(){ rmdir "$LLOCK" 2>/dev/null; }
# aggressive launch floor: try when there's a fighting chance (below true peak -> may OOM -> retry)
floor_for(){ case "$1" in 1) echo 4500;; 2) echo 5500;; 4) echo 8000;; 8) echo 13000;; 16) echo 17000;; esac; }
gpu_free(){ nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }
has_result(){ grep -qE "3D Dice \(mean" "history/3D/bscmp_$1/tta_test_log.txt" 2>/dev/null; }

echo "[bw$WID] start (try-retry mode) $(date)"
while true; do
  claimed=""
  while IFS= read -r line; do
    line="${line%%#*}"; line="$(echo $line)"; [ -z "$line" ] && continue
    m=$(echo "$line" | awk '{print $1}'); bs=$(echo "$line" | awk '{print $2}')
    [ -z "$m" ] || [ -z "$bs" ] && continue
    if mkdir "$CLAIM/${m}_bs${bs}" 2>/dev/null; then claimed="$m $bs"; break; fi
  done < "$JOBS"
  [ -z "$claimed" ] && { echo "[bw$WID] queue empty, exit $(date)"; break; }
  m=$(echo "$claimed" | awk '{print $1}'); bs=$(echo "$claimed" | awk '{print $2}')
  cell="${m}_bs${bs}"; LOG="$SP/log_bscmp_${cell}.log"; FLOOR=$(floor_for "$bs")
  echo "[bw$WID] === claim $m bs$bs (try floor ${FLOOR}MB) $(date) ==="
  if has_result "$cell"; then echo "[bw$WID] $cell already has result, skip"; continue; fi
  attempt=0; resolved=0
  while [ $attempt -lt $MAXATT ]; do
    attempt=$((attempt+1))
    llock_acquire
    n=0; while [ "$(gpu_free)" -lt "$FLOOR" ]; do
      echo "[bw$WID] $cell wait floor: free=$(gpu_free)MB<${FLOOR} (att$attempt, $((n/2))min)"; sleep 30; n=$((n+1)); done
    echo "[bw$WID] $cell LAUNCH attempt $attempt (free=$(gpu_free)MB) $(date)"
    bash script/run_bs_compare.sh "$m" "$bs" >> "$LOG" 2>&1 &
    jpid=$!; sleep 60; llock_release; wait $jpid
    if has_result "$cell"; then echo "### RESULT $cell (attempt $attempt) $(date)" | tee -a "$LOG"; resolved=1; break; fi
    if grep -qiE "out of memory|CUDA error|CUBLAS" "$LOG"; then
      echo "### OOM_RETRY $cell attempt $attempt -> wait $((RETRY_WAIT/60))min $(date)" | tee -a "$LOG"; sleep $RETRY_WAIT; continue; fi
    echo "### FAILED_OTHER $cell (non-OOM; see log) $(date)" | tee -a "$LOG"; resolved=1; break
  done
  [ $resolved -eq 0 ] && echo "### GAVEUP_OOM $cell after $attempt attempts (exceeds available memory) $(date)" | tee -a "$LOG"
  echo "[bw$WID] === finished $cell (resolved=$resolved) $(date) ==="
done
