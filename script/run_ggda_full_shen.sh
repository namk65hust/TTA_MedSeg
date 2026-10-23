#!/bin/bash
# gated-GDA FULL-PARAM update on Shen->Mont (UNet, batch-stat). args: <lr> <steps> <tag>
LR=$1; STEPS=$2; TAG=$3
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-4000}
while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ] && break; sleep 30; done
echo "########## FULL-SHEN $TAG (lr=$LR steps=$STEPS full_params) ########## $(date)"
python adapt/test_tta.py --exp_name "UNET/full_shen_${TAG}" --adapter gated_global_descriptor_adaptor \
    --arch unet --pretrain history/UNET/prep_shenzhen/prep_last_50.pth --data montgomery --ggda_mode full \
    --tta_lr "$LR" --tta_steps "$STEPS" --trainable_affine_layers bn --gda_full_params \
    --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 --gda_lambda_view 1 --gda_lambda_anchor 0 \
    --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 --no_visualize || echo "[full_shen $TAG] FAILED"
echo "########## FULL_SHEN_DONE $TAG ########## $(date)"
