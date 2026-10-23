#!/bin/bash
# UNet Phase-1 NO-ADAPT cross-domain eval: each trained source UNet -> its target.
#   isic->ph2, tn3k->ddti, shenzhen->montgomery, crag->glas.
# Results/logs under history/UNET/noadapt_<src>_to_<tgt>/.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
CKPT=${CKPT:-last_epoch_80.pth}
for pair in "isic:ph2" "tn3k:ddti" "shenzhen:montgomery" "crag:glas"; do
  SRC=${pair%%:*}; TGT=${pair##*:}
  C=history/UNET/$SRC/$CKPT
  if [ ! -f "$C" ]; then echo "[$SRC->$TGT] missing $C -> skip"; continue; fi
  echo "########## UNET NOADAPT $SRC -> $TGT ########## $(date)"
  python test_unet.py --checkpoint "$C" --data "$TGT" \
      --exp_name "UNET/noadapt_${SRC}_to_${TGT}" --no_visualize \
      || echo "[$SRC->$TGT] UNET NOADAPT FAILED"
  echo "########## UNET_NOADAPT_DONE $SRC $TGT ########## $(date)"
done
echo "########## ALL_UNET_NOADAPT_DONE ########## $(date)"
