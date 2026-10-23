#!/bin/bash
# Phase-1 ResNet50-UNet (ImageNet-pretrained encoder) training on 4 source datasets,
# 80 epochs each -> history/UNET/<data>/. GPU-gated sequential.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-6000}
EPOCH=${EPOCH:-80}
DATASETS=${DATASETS:-"isic tn3k shenzhen crag"}
for d in $DATASETS; do
  echo "[guard] $(date) waiting for >= ${THRESH}MB free GPU before $d ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> $d $(date)"; break; fi
    sleep 60
  done
  echo "########## UNET PHASE-1 on $d ($EPOCH ep) ########## $(date)"
  python train_unet.py --data "$d" --epoch "$EPOCH" --batch_size 16 --num_workers 8 \
      || echo "[$d] UNET PHASE-1 FAILED"
  echo "########## UNET_DONE $d ########## $(date)"
done
echo "########## ALL_UNET_DONE ########## $(date)"
