#!/bin/bash
# Preparation-phase training WARM-STARTED FROM THE PHASE-1 CHECKPOINT (instead of
# ImageNet) — makes prep's init identical to phase-2's (ImageNet -> 100-ep phase-1
# seg), so prep-vs-phase2-noadapt isolates the auxiliary-task design, not the
# training budget. Same recipe as the ImageNet-init prep runs otherwise (50 ep,
# SGD+poly, SDF + Global Descriptors + transform consistency). arg: {isic,shenzhen,tn3k}.
KEY=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
EPOCH=${EPOCH:-50}
case $KEY in
  isic)     SRC=isic;     TGT=ph2;        P1=history/transunet_isic_stage1/last_epoch_101.pth ;;
  shenzhen) SRC=shenzhen; TGT=montgomery; P1=history/transunet_shenzhen_stage1/last_epoch_100.pth ;;
  tn3k)     SRC=tn3k;     TGT=ddti;       P1=history/transunet_tn3k_stage1/last_epoch_101.pth ;;
  *) echo "unknown $KEY"; exit 1 ;;
esac

echo "########## [$KEY] PREP(P1-init) TRAIN on $SRC ($EPOCH ep) from $P1 -> eval $TGT ########## $(date)"
python train_prep.py --exp_name "prep_${SRC}_p1init" --data "$SRC" --target_data "$TGT" \
    --stage1_pth "$P1" --no-load_imagenet_pretrain \
    --epoch "$EPOCH" --batch_size 8 --num_workers 8 \
    --lambda_global 1.0 --lambda_trans 1.0 --consis_weight 5.0 --descriptors all \
    || echo "[$KEY] PREP P1-init FAILED"

echo "########## PREP_P1INIT_TRACK_DONE $KEY ########## $(date)"
