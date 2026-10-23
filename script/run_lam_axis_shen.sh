#!/bin/bash
# Sweep ONE lambda weight over 20 wide-range values on Shen->Mont gated-GDA (batch-stat).
# Other lambdas held at default (ent/corr/global/view=1, anchor=0). Self-anchored:
# each axis includes its own default (v=1 for ent/corr/global/view, v=0 for anchor).
# usage: bash script/run_lam_axis_shen.sh <ent|corr|global|view|anchor>
AXIS=$1
cd /mnt/disk1/namnp/Exp-TransUNet
VALUES="0 0.001 0.003 0.01 0.03 0.1 0.2 0.5 1 2 3 5 10 20 30 50 100 200 500 1000"
for v in $VALUES; do
  E=1; C=1; G=1; V=1; A=0
  case $AXIS in
    ent) E=$v ;; corr) C=$v ;; global) G=$v ;; view) V=$v ;; anchor) A=$v ;;
    *) echo "bad axis $AXIS (use ent|corr|global|view|anchor)"; exit 1 ;;
  esac
  tag="${AXIS}_$(echo "$v" | tr '.' 'p')"
  bash script/run_ggda_lambda_shen.sh "$E" "$C" "$G" "$V" "$A" "$tag"
done
echo "########## LAM_AXIS_DONE $AXIS ########## $(date)"
