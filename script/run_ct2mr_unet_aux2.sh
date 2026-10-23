#!/bin/bash
# CT->MR UNet aux worker 2: deynet then shapedict (sequential). Gated on PREP completion.
# Runs concurrently with aux1 (energy) -> at most 2 aux trainings (bs8, ~7GB each) + light evals.
cd /mnt/disk1/namnp/Exp-TransUNet
SP=/tmp/claude-1000/-home-vaipe-namnp-Exp-TransUNet/51d30724-ae2c-4c54-9a59-a6f7cf3ece76/scratchpad
PREP=history/UNET_PREP/mmwhs_ctsrc/prep_last_50.pth
echo "[aux2] waiting for prep ($PREP) before starting deynet/shapedict..." | tee -a "$SP/ct2mr_deynet.log"
while [ ! -f "$PREP" ]; do sleep 60; done
echo "[aux2] prep ready, starting deynet $(date)" | tee -a "$SP/ct2mr_deynet.log"
bash script/run_ct2mr_unet.sh train_deynet 2>&1 | tee -a "$SP/ct2mr_deynet.log"
echo "[aux2] deynet done, starting shapedict $(date)" | tee -a "$SP/ct2mr_shapedict.log"
bash script/run_ct2mr_unet.sh train_shapedict 2>&1 | tee -a "$SP/ct2mr_shapedict.log"
echo "[aux2] shapedict done $(date)" | tee -a "$SP/ct2mr_shapedict.log"
