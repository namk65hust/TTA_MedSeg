#!/bin/bash
# One TTA baseline (ORIGINAL version) on the phase-1 ResNet50-UNet, across the 4 src->tgt pairs.
# Shared config (matches the gated-GDA proposal): --arch unet, BN affine, lr 1e-5, 5 steps.
# usage: METHOD=tent_phase1 bash script/run_baseline_tta_unet.sh
#   METHOD in {tent_phase1, sar_phase1, cotta_phase1, shape_moment_phase1}
# Saves to history/UNET/bl_<short>_<src>_to_<tgt>/.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
METHOD=${METHOD:?set METHOD=tent_phase1|sar_phase1|cotta_phase1|shape_moment_phase1}
SHORT=${METHOD%_phase1}
THRESH=${THRESH:-3500}
for pair in "isic:ph2" "tn3k:ddti" "shenzhen:montgomery" "crag:glas"; do
  SRC=${pair%%:*}; TGT=${pair##*:}
  CKPT=history/UNET/$SRC/last_epoch_80.pth
  if [ ! -f "$CKPT" ]; then echo "[$SRC->$TGT] missing $CKPT -> skip"; continue; fi
  echo "[guard] $(date) waiting >= ${THRESH}MB free before $SHORT $SRC->$TGT ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> $SHORT $SRC->$TGT $(date)"; break; fi
    sleep 30
  done
  echo "########## BL $METHOD $SRC -> $TGT ########## $(date)"
  python adapt/test_tta.py --exp_name "UNET/bl_${SHORT}_${SRC}_to_${TGT}" \
      --adapter "$METHOD" --arch unet --pretrain "$CKPT" --data "$TGT" \
      --trainable_affine_layers bn --tta_lr 1e-5 --tta_steps 5 --no_visualize \
      || echo "[$METHOD $SRC->$TGT] FAILED"
  echo "########## BL_DONE $METHOD $SRC $TGT ########## $(date)"
done
echo "########## ALL_BL_DONE $METHOD ########## $(date)"
