#!/bin/bash
# One ISIC->PH2 gated-GDA (UNet, lr 1e-5, full, KEEP-BN-STATS) run at given lambdas.
# args: <corr> <global> <view> <anchor>   (lambda_ent fixed 1.0)
# Saves to history/UNET/kbn_c<corr>g<global>v<view>a<anchor>/.
C=$1; G=$2; V=$3; A=$4
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
TAG="c${C}g${G}v${V}a${A}"
echo "########## KBN-GRID isic->ph2 lr1e5 keepbn corr=$C global=$G view=$V anchor=$A ($TAG) ########## $(date)"
python adapt/test_tta.py --exp_name "UNET/kbn_${TAG}" --adapter gated_global_descriptor_adaptor \
    --arch unet --pretrain history/UNET/prep_isic/prep_last_50.pth --data ph2 --ggda_mode full \
    --tta_lr 1e-5 --tta_steps 5 --trainable_affine_layers bn \
    --gda_lambda_ent 1.0 --gda_lambda_corr "$C" --gda_lambda_global "$G" --gda_lambda_view "$V" --gda_lambda_anchor "$A" \
    --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 --gda_keep_bn_stats --no_visualize || echo "[kbn $TAG] FAILED"
echo "########## KBN_GRID_DONE $TAG ########## $(date)"
