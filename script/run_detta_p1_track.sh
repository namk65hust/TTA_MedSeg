#!/bin/bash
# DeTTA baseline on ONE track (phase-1 / vanilla-TransUNet setting).
#   Step 1: denoising-train DeY-TransUNet on the SOURCE (bootstrap from the
#           existing phase-1 checkpoint + add a Noise2Void denoising decoder).
#   Step 2: DeTTA test-time adaptation on the TARGET (denoising-loss step on
#           LN+GN, K=2 masked-average prediction).
# Repo-standard TTA knobs (tta_lr 1e-4, tta_steps 5, ln gn) + DeY-Net training
# knobs (Adam 1e-4, bs 8, mask ratio 0.1). arg: track key {shenzhen,isic,crag,tn3k,lits}.
KEY=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
EPOCH=${EPOCH:-40}
EVAL_FLAGS=""
case $KEY in
  shenzhen) SRC=shenzhen; TGT=montgomery; P1=history/transunet_shenzhen_stage1/last_epoch_100.pth ;;
  isic)     SRC=isic; TGT=ph2; P1=history/transunet_isic_stage1/last_epoch_101.pth; EVAL_FLAGS="--ph2_test" ;;
  crag)     SRC=crag; TGT=glas; P1=history/transunet_crag_stage1/last_epoch_101.pth ;;
  tn3k)     SRC=tn3k; TGT=ddti; P1=history/transunet_tn3k_stage1/last_epoch_101.pth ;;
  lits)     SRC=lits; TGT=3d-ircadb; P1=history/transunet_lits_stage1_gray/last_epoch_50.pth; EVAL_FLAGS="--eval_3d" ;;
  *) echo "unknown $KEY"; exit 1 ;;
esac

DEYNET_EXP=deynet_${SRC}
DEYNET_CKPT=history/${DEYNET_EXP}/deynet_last_${EPOCH}.pth

echo "########## [$KEY] STEP 1: DeY-Net denoising training on $SRC ($EPOCH ep) ########## $(date)"
if [ -f "$DEYNET_CKPT" ]; then
  echo "[$KEY] found existing $DEYNET_CKPT -> skip training"
else
  python train_deynet.py --exp_name "$DEYNET_EXP" --data "$SRC" --stage1_pth "$P1" \
      --epoch "$EPOCH" --base_lr 1e-4 --batch_size 8 \
      --lambda_de 1.0 --de_ramp_epochs 20 --mask_ratio 0.1 --num_workers 8 \
      || { echo "[$KEY] DeY-Net TRAIN FAILED"; exit 1; }
fi
ls -la "$DEYNET_CKPT" || { echo "[$KEY] missing DeY-Net checkpoint"; exit 1; }

echo "########## [$KEY] STEP 2: DeTTA test-time adaptation on $TGT ########## $(date)"
python adapt/test_tta.py --exp_name "exp_${KEY}_p3_detta" --adapter detta_phase1 \
    --checkpoint "$DEYNET_CKPT" --data "$TGT" --cls_label_source none \
    --tta_lr 1e-4 --tta_steps 5 --trainable_affine_layers ln gn --no_visualize $EVAL_FLAGS \
    || echo "[$KEY] DeTTA eval FAILED"

echo "########## DETTA_TRACK_DONE $KEY ########## $(date)"
