#!/bin/bash
# One TTA baseline with --gda_keep_bn_stats (KEEP source BN running stats, adapt BN
# affine by gradient only) on the phase-1 ResNet50-UNet, across the 4 src->tgt pairs.
# Isolates knob-2 (gradient) by freezing knob-1 (AdaBN statistic swap).
# usage: METHOD=tent_phase1 bash script/run_baseline_keepbn_unet.sh
#   METHOD in {tent_phase1, sar_phase1, eata_phase1, cotta_phase1, shape_moment_phase1}
# Saves to history/UNET/blk_<short>_<src>_to_<tgt>/.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
METHOD=${METHOD:?set METHOD=tent_phase1|sar_phase1|eata_phase1|cotta_phase1|shape_moment_phase1}
SHORT=${METHOD%_phase1}
THRESH=${THRESH:-3500}
for pair in "isic:ph2" "tn3k:ddti" "shenzhen:montgomery" "crag:glas"; do
  SRC=${pair%%:*}; TGT=${pair##*:}
  CKPT=history/UNET/$SRC/last_epoch_80.pth
  if [ ! -f "$CKPT" ]; then echo "[$SRC->$TGT] missing $CKPT -> skip"; continue; fi
  echo "[guard] $(date) waiting >= ${THRESH}MB free before $SHORT-keepbn $SRC->$TGT ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> $SHORT-keepbn $SRC->$TGT $(date)"; break; fi
    sleep 30
  done
  echo "########## BLK $METHOD (keepbn) $SRC -> $TGT ########## $(date)"
  python adapt/test_tta.py --exp_name "UNET/blk_${SHORT}_${SRC}_to_${TGT}" \
      --adapter "$METHOD" --arch unet --pretrain "$CKPT" --data "$TGT" \
      --trainable_affine_layers bn --tta_lr 1e-5 --tta_steps 5 --gda_keep_bn_stats --no_visualize \
      || echo "[$METHOD $SRC->$TGT keepbn] FAILED"
  echo "########## BLK_DONE $METHOD $SRC $TGT ########## $(date)"
done
echo "########## ALL_BLK_DONE $METHOD ########## $(date)"
