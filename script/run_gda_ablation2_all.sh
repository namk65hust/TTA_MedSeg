#!/bin/bash
# Sequential orchestrator for the 3D component ablation:
#   UNet: {nogate,noglobal,nosdf} x {mmwhs,lits}   (6 new)
#   TransUNet backfill: {noglobal} x {mmwhs,lits}   (2 new; nogate & nosdf already done for TU 3D)
# Single queue -> no self-collision. Each run is idempotent (skips if a result exists).
cd /mnt/disk1/namnp/Exp-TransUNet
LOGDIR=/tmp/claude-1000/-home-vaipe-hungnc-Exp-TransUNet/0b2177ed-6111-46f0-a85f-c20ccd2a7fd2/scratchpad
export GDA_THRESH=${GDA_THRESH:-8000}
COMBOS=(
  "unet mmwhs nogate" "unet mmwhs noglobal" "unet mmwhs nosdf"
  "unet lits nogate"  "unet lits noglobal"  "unet lits nosdf"
  "transunet mmwhs noglobal" "transunet lits noglobal"
)
for C in "${COMBOS[@]}"; do
  read -r ARCH SRC ABL <<< "$C"
  THRESH=$GDA_THRESH bash script/run_gda_ablation.sh "$ARCH" "$SRC" "$ABL" 2>&1 | tee -a "$LOGDIR/gdaabl2_seq.log"
done
echo "ALL_SEQ2_DONE" | tee -a "$LOGDIR/gdaabl2_seq.log"
