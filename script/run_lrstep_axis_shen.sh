#!/bin/bash
# Sweep tta_steps {1,2,5,10} at a fixed lr. args: <lr> <lrtag>
LR=$1; LRTAG=$2
cd /mnt/disk1/namnp/Exp-TransUNet
for s in 1 2 5 10; do bash script/run_ggda_lrstep_shen.sh "$LR" "$s" "${LRTAG}_s${s}"; done
echo "########## LRSTEP_AXIS_DONE $LRTAG ########## $(date)"
