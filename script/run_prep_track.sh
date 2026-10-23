#!/bin/bash
# Preparation-phase training (original TransUNet + SDF + Global Descriptor Module +
# transform consistency) on ONE track, then cross-domain seg eval on the target.
#   isic->ph2 (RGB), shenzhen->montgomery (gray), tn3k->ddti (gray).
# arg: track key {isic,shenzhen,tn3k}.
KEY=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
EPOCH=${EPOCH:-50}
case $KEY in
  isic)     SRC=isic;     TGT=ph2 ;;
  shenzhen) SRC=shenzhen; TGT=montgomery ;;
  tn3k)     SRC=tn3k;     TGT=ddti ;;
  *) echo "unknown $KEY"; exit 1 ;;
esac

echo "########## [$KEY] PREP TRAIN on $SRC ($EPOCH ep) -> eval on $TGT ########## $(date)"
python train_prep.py --exp_name "prep_${SRC}" --data "$SRC" --target_data "$TGT" \
    --epoch "$EPOCH" --batch_size 8 --num_workers 8 \
    --lambda_global 1.0 --lambda_trans 1.0 --consis_weight 5.0 --descriptors all \
    || echo "[$KEY] PREP FAILED"

echo "########## PREP_TRACK_DONE $KEY ########## $(date)"
