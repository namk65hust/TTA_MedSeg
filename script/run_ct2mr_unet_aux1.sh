#!/bin/bash
# CT->MR UNet aux worker 1: energy model. Gated on PREP completion so it never overlaps the
# memory-heavy prep stage (prep runs alone in worker A); overlaps only worker A's light batch-1 evals.
cd /mnt/disk1/namnp/Exp-TransUNet
SP=/tmp/claude-1000/-home-vaipe-namnp-Exp-TransUNet/51d30724-ae2c-4c54-9a59-a6f7cf3ece76/scratchpad
PREP=history/UNET_PREP/mmwhs_ctsrc/prep_last_50.pth
echo "[aux1] waiting for prep ($PREP) before starting energy..." | tee -a "$SP/ct2mr_energy.log"
while [ ! -f "$PREP" ]; do sleep 60; done
echo "[aux1] prep ready, starting energy $(date)" | tee -a "$SP/ct2mr_energy.log"
bash script/run_ct2mr_unet.sh train_energy 2>&1 | tee -a "$SP/ct2mr_energy.log"
echo "[aux1] energy done $(date)" | tee -a "$SP/ct2mr_energy.log"
