#!/bin/bash
# One Shenzhen->Montgomery gated-GDA (UNet, BATCH-STAT / no keep_bn) run with explicit
# lambda weights. args: <ent> <corr> <global> <view> <anchor> <tag>
# Fixed: --arch unet, ggda full, tta_lr 1e-5, 5 steps, bn, default gate, num_aug 4.
# Saves to history/UNET/lam_shen_<tag>/.
E=$1; C=$2; G=$3; V=$4; A=$5; TAG=$6
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-3000}
PREP=history/UNET/prep_shenzhen/prep_last_50.pth
echo "[guard] $(date) wait >=${THRESH}MB for lam_shen_$TAG ..."
while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' ')
  [ "${free:-0}" -ge "$THRESH" ] && break; sleep 30; done
echo "########## LAM-SHEN $TAG (ent=$E corr=$C global=$G view=$V anchor=$A) ########## $(date)"
python adapt/test_tta.py --exp_name "UNET/lam_shen_${TAG}" --adapter gated_global_descriptor_adaptor \
    --arch unet --pretrain "$PREP" --data montgomery --ggda_mode full \
    --tta_lr 1e-5 --tta_steps 5 --trainable_affine_layers bn \
    --gda_lambda_ent "$E" --gda_lambda_corr "$C" --gda_lambda_global "$G" --gda_lambda_view "$V" --gda_lambda_anchor "$A" \
    --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 \
    --no_visualize || echo "[lam_shen $TAG] FAILED"
echo "########## LAM_SHEN_DONE $TAG ########## $(date)"
