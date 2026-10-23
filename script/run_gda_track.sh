#!/bin/bash
# global_descriptor_adaptor: test-time adaptation of a PREPARED (Phase-1-warm-started)
# PrepTransUNet on the target, guided by its frozen probabilistic Global Descriptor heads.
# args: <track key {isic,shenzhen,tn3k}> [mode {source_only,entropy_only,global_only,full}]
# source_only reproduces the prep model's no-adaptation target Dice (sanity + baseline).
KEY=$1
MODE=${2:-full}
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
case $KEY in
  isic)     TGT=ph2;        PREP=history/prep_isic_p1init/prep_last_50.pth ;;
  shenzhen) TGT=montgomery; PREP=history/prep_shenzhen_p1init/prep_last_50.pth ;;
  tn3k)     TGT=ddti;       PREP=history/prep_tn3k_p1init/prep_last_50.pth ;;
  *) echo "unknown $KEY"; exit 1 ;;
esac
[ -f "$PREP" ] || { echo "[$KEY] missing prep checkpoint $PREP"; exit 1; }

echo "########## [$KEY] GDA ($MODE) on $TGT from $PREP ########## $(date)"
python adapt/test_tta.py --exp_name "exp_${KEY}_p3_gda_${MODE}" --adapter global_descriptor_adaptor \
    --pretrain "$PREP" --data "$TGT" --gda_mode "$MODE" \
    --tta_lr 1e-4 --tta_steps 5 --trainable_affine_layers ln gn \
    --gda_lambda_ent 1.0 --gda_lambda_corr 1.0 --gda_lambda_global 1.0 --gda_lambda_view 1.0 --gda_lambda_anchor 0.0 \
    --no_visualize || echo "[$KEY/$MODE] GDA FAILED"

echo "########## GDA_TRACK_DONE $KEY $MODE ########## $(date)"
