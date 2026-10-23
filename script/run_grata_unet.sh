#!/bin/bash
# GraTa (Chen et al., AAAI 2025) TTA on the phase-1 ResNet50-UNet, ONE src->tgt pair.
# GraTa-native config: base lr 1e-4 (dynamically scaled per image by grad cosine),
# 1 step/image, BN affine, batch-stat (AdaBN), episodic.
# usage: bash script/run_grata_unet.sh <src> <tgt>
# Saves to history/UNET/bl_grata_<src>_to_<tgt>/.
SRC=$1; TGT=$2
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
CKPT=history/UNET/$SRC/last_epoch_80.pth
if [ ! -f "$CKPT" ]; then echo "[$SRC->$TGT] missing $CKPT -> abort"; exit 1; fi
echo "########## GRATA $SRC -> $TGT ########## $(date)"
python adapt/test_tta.py --exp_name "UNET/bl_grata_${SRC}_to_${TGT}" \
    --adapter grata_phase1 --arch unet --pretrain "$CKPT" --data "$TGT" \
    --trainable_affine_layers bn --tta_lr 1e-4 --tta_steps 1 --no_visualize \
    || echo "[grata $SRC->$TGT] FAILED"
echo "########## GRATA_DONE $SRC $TGT ########## $(date)"
