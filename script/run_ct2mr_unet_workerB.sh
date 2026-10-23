#!/bin/bash
# CT->MR UNet — WORKER B: aux source models (energy/deynet/shapedict). Each blocks on phase-1 completion.
cd /mnt/disk1/namnp/Exp-TransUNet
LOG=${LOG:-/tmp/claude-1000/-home-vaipe-namnp-Exp-TransUNet/51d30724-ae2c-4c54-9a59-a6f7cf3ece76/scratchpad/ct2mr_workerB.log}
run(){ echo "==== [B] $1 START $(date) ====" | tee -a "$LOG"; bash script/run_ct2mr_unet.sh "$1" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}; echo "==== [B] $1 EXIT=$rc $(date) ====" | tee -a "$LOG"; return $rc; }
echo "#### WORKER_B begin $(date)" | tee -a "$LOG"
for m in train_energy train_deynet train_shapedict; do
  run "$m" || echo "#### WORKER_B: $m failed, continue" | tee -a "$LOG"
done
echo "#### WORKER_B_ALL_DONE $(date)" | tee -a "$LOG"
