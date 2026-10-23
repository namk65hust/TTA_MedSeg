#!/bin/bash
# Wait for the main 3-phase driver to finish, then evaluate the PHASE-1 (vanilla
# TransUNet) checkpoint on 3D-IRCADb with no adaptation (phase1-noadapt).
# Uses last_epoch_50.pth (the same checkpoint that seeds phase 2), falling back
# to best_model.pth.
cd /mnt/disk1/namnp/Exp-TransUNet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

echo "[monitor] waiting for run_liver_3phase.sh to finish... $(date)"
while pgrep -f run_liver_3phase.sh >/dev/null 2>&1; do
  sleep 60
done
echo "[monitor] main driver finished. $(date)"

CKPT1=history/transunet_lits_stage1_gray/last_epoch_50.pth
if [ ! -f "$CKPT1" ]; then
  CKPT1=history/transunet_lits_stage1/last_epoch_50.pth
fi
echo "[monitor] phase1-noadapt using $CKPT1"

python adapt/test_tta.py \
    --exp_name exp_lits_ircad_phase3_noadapt_phase1 \
    --adapter noadapt_phase1 \
    --checkpoint "$CKPT1" \
    --data 3d-ircadb \
    --no_visualize

echo "[monitor] DONE_PHASE1_NOADAPT $(date)"
