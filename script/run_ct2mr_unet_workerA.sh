#!/bin/bash
# CT->MR UNet — WORKER A: phase-1 -> prep -> all 10 evals (dependent evals block on worker-B ckpts).
cd /mnt/disk1/namnp/Exp-TransUNet
LOG=${LOG:-/tmp/claude-1000/-home-vaipe-namnp-Exp-TransUNet/51d30724-ae2c-4c54-9a59-a6f7cf3ece76/scratchpad/ct2mr_workerA.log}
run(){ echo "==== [A] $1 START $(date) ====" | tee -a "$LOG"; bash script/run_ct2mr_unet.sh "$1" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}; echo "==== [A] $1 EXIT=$rc $(date) ====" | tee -a "$LOG"; return $rc; }
echo "#### WORKER_A begin $(date)" | tee -a "$LOG"
run train_p1   || { echo "#### WORKER_A abort: phase-1 failed" | tee -a "$LOG"; exit 1; }
run train_prep || echo "#### WORKER_A: prep failed (prep/gatedgda evals will block)" | tee -a "$LOG"
for m in phase1_noadapt tent sar shape_moment grata prepnoadapt gatedgda detta pttea shapedict; do
  run "$m" || echo "#### WORKER_A: eval $m failed, continue" | tee -a "$LOG"
done
echo "#### WORKER_A_ALL_DONE $(date)" | tee -a "$LOG"
