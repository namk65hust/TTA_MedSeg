#!/bin/bash
# Preparation-phase ResNet50-UNet on 4 sources (50 ep each), warm-started from the
# UNet Phase-1 checkpoints, with end-of-run no-adapt cross-domain eval:
#   isic->ph2, tn3k->ddti, shenzhen->montgomery, crag->glas.
# Saves to history/UNET_PREP/<data>/. GPU-gated sequential.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-8000}
EPOCH=${EPOCH:-50}
DATASETS=${DATASETS:-"isic tn3k shenzhen crag"}
for d in $DATASETS; do
  P1=history/UNET/$d/last_epoch_80.pth
  if [ ! -f "$P1" ]; then echo "[$d] missing phase-1 ckpt $P1 -> skip"; continue; fi
  echo "[guard] $(date) waiting for >= ${THRESH}MB free GPU before $d ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> $d $(date)"; break; fi
    sleep 60
  done
  echo "########## PREP-UNET on $d ($EPOCH ep, warm-start $P1) ########## $(date)"
  python train_prep_unet.py --data "$d" --stage1_pth "$P1" --epoch "$EPOCH" \
      --batch_size 16 --num_workers 8 || echo "[$d] PREP-UNET FAILED"
  echo "########## PREP_UNET_DONE $d ########## $(date)"
done
echo "########## ALL_PREP_UNET_DONE ########## $(date)"
