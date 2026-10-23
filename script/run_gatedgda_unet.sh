#!/bin/bash
# gated_global_descriptor_adaptor on the PREP-UNet (ResNet50-UNet) checkpoints.
# Adapts BatchNorm affine (the UNet's norm layers) — tent-style. Frozen teacher +
# reliability gate. Pairs: isic->ph2, tn3k->ddti, shenzhen->montgomery, crag->glas.
# Compare vs prep-UNet no-adapt (0.9291 / 0.6559 / 0.8991 / 0.6442).
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-8000}
MODE=${MODE:-full}
LR=${LR:-1e-5}
LRTAG=lr$(echo "$LR" | tr -d '.-')
DATASETS=${DATASETS:-"isic tn3k shenzhen crag"}
for k in $DATASETS; do
  case $k in
    isic)     TGT=ph2 ;;
    tn3k)     TGT=ddti ;;
    shenzhen) TGT=montgomery ;;
    crag)     TGT=glas ;;
    *) echo "unknown $k"; continue ;;
  esac
  PREP=history/UNET/prep_$k/prep_last_50.pth
  if [ ! -f "$PREP" ]; then echo "[$k] missing $PREP -> skip"; continue; fi
  echo "[guard] $(date) waiting for >= ${THRESH}MB free GPU before $k/$MODE ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$THRESH" ]; then echo "[guard] ${free}MB free -> $k/$MODE $(date)"; break; fi
    sleep 60
  done
  echo "########## UNET-GATED-GDA ($MODE, $LRTAG) $k -> $TGT from $PREP ########## $(date)"
  python adapt/test_tta.py --exp_name "UNET/ugda_${k}_${LRTAG}" --adapter gated_global_descriptor_adaptor \
      --arch unet --pretrain "$PREP" --data "$TGT" --ggda_mode "$MODE" \
      --tta_lr "$LR" --tta_steps 5 --trainable_affine_layers bn \
      --gda_lambda_ent 1.0 --gda_lambda_corr 1.0 --gda_lambda_global 1.0 --gda_lambda_view 1.0 --gda_lambda_anchor 0.0 \
      --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 --no_visualize || echo "[$k/$MODE] UNET-GATED-GDA FAILED"
  echo "########## UGDA_TRACK_DONE $k $MODE ########## $(date)"
done
echo "########## ALL_UGDA_DONE ########## $(date)"
