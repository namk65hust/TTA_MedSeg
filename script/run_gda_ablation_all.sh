#!/bin/bash
# Sequential orchestrator for the gated-GDA TransUNet ablation (12 runs = 6 transfers x {nogate,nosdm}).
# Single queue -> at most ONE of our jobs on the GPU at a time (no self-collision). Each per-run
# script is idempotent (skips if a valid result already exists), so this whole batch is safe to re-run.
cd /mnt/disk1/namnp/Exp-TransUNet
LOGDIR=/tmp/claude-1000/-home-vaipe-hungnc-Exp-TransUNet/0b2177ed-6111-46f0-a85f-c20ccd2a7fd2/scratchpad
export GDA_THRESH=${GDA_THRESH:-8000}

# fast 2D pairs first (also re-smoke both ablation code paths), heavy 3D (mmwhs, lits) last
COMBOS=(
  "crag nogate" "crag nosdm"
  "isic nogate" "isic nosdm"
  "tn3k nogate" "tn3k nosdm"
  "shenzhen nogate" "shenzhen nosdm"
  "mmwhs nogate" "mmwhs nosdm"
  "lits nogate" "lits nosdm"
)
for C in "${COMBOS[@]}"; do
  SRC=${C% *}; ABL=${C#* }
  THRESH=$GDA_THRESH bash script/run_gda_ablation_tu.sh "$SRC" "$ABL" 2>&1 | tee -a "$LOGDIR/gdaabl_seq.log"
done
echo "ALL_SEQ_DONE" | tee -a "$LOGDIR/gdaabl_seq.log"
