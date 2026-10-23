#!/bin/bash
# gated_global_descriptor_adaptor: frozen-teacher, reliability-gated TTA of a PREPARED
# (Phase-1-warm-started) PrepTransUNet on the target.
# args: <track {isic,shenzhen,tn3k}> [mode {source_only,entropy_only,ungated_global,gated_global,full}]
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

echo "########## [$KEY] GATED-GDA ($MODE) on $TGT from $PREP ########## $(date)"
python adapt/test_tta.py --exp_name "exp_${KEY}_p3_ggda_${MODE}" --adapter gated_global_descriptor_adaptor \
    --pretrain "$PREP" --data "$TGT" --ggda_mode "$MODE" \
    --tta_lr 1e-4 --tta_steps 5 --trainable_affine_layers ln gn \
    --gda_lambda_ent 1.0 --gda_lambda_corr 1.0 --gda_lambda_global 1.0 --gda_lambda_view 1.0 --gda_lambda_anchor 0.0 \
    --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 --no_visualize || echo "[$KEY/$MODE] GATED-GDA FAILED"

echo "########## GGDA_TRACK_DONE $KEY $MODE ########## $(date)"
