#!/bin/bash
# DeTTA UNet track: (1) train DeY-UNet source denoising (warm-start phase-1, 40 ep) on each
# source, then (2) run DeTTA on each target. Shared TTA config: --arch unet, BN affine, lr 1e-5, 5 steps.
# Saves training to history/UNET/deynet_<src>/ and adaptation to history/UNET/bl_detta_<src>_to_<tgt>/.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-7000}
EPOCH=${EPOCH:-40}
for pair in "isic:ph2" "tn3k:ddti" "shenzhen:montgomery" "crag:glas"; do
  SRC=${pair%%:*}; TGT=${pair##*:}
  P1=history/UNET/$SRC/last_epoch_80.pth
  DEY=history/UNET/deynet_$SRC/deynet_last_${EPOCH}.pth
  if [ ! -f "$P1" ]; then echo "[$SRC] missing $P1 -> skip"; continue; fi
  if [ ! -f "$DEY" ]; then
    echo "[guard] $(date) waiting >= ${THRESH}MB free before DeY-UNet train $SRC ..."
    while true; do
      free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
      if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> DeY train $SRC $(date)"; break; fi
      sleep 30
    done
    echo "########## DEYUNET TRAIN $SRC ($EPOCH ep) ########## $(date)"
    python train_deynet_unet.py --data "$SRC" --stage1_pth "$P1" --epoch "$EPOCH" \
        --batch_size 16 --num_workers 8 || { echo "[$SRC] DEYUNET TRAIN FAILED"; continue; }
  fi
  if [ ! -f "$DEY" ]; then echo "[$SRC] DeY ckpt still missing -> skip detta"; continue; fi
  echo "########## DETTA $SRC -> $TGT ########## $(date)"
  python adapt/test_tta.py --exp_name "UNET/bl_detta_${SRC}_to_${TGT}" \
      --adapter detta_phase1 --arch unet --pretrain "$DEY" --data "$TGT" \
      --trainable_affine_layers bn --tta_lr 1e-5 --tta_steps 5 --no_visualize \
      || echo "[detta $SRC->$TGT] FAILED"
  echo "########## DETTA_DONE $SRC $TGT ########## $(date)"
done
echo "########## ALL_DEYUNET_DETTA_DONE ########## $(date)"
