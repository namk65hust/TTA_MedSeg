#!/bin/bash
# One ISIC->PH2 gated-GDA (UNet, lr 1e-5, full) run at a given --ggda_gate_skip_thresh.
# arg: <skip_thresh e.g. 0.1>. Saves to history/UNET/ugda_isic_lr1e5_skip0p<n>/.
S=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
TAG="skip0p${S#0.}"
echo "########## UGDA ISIC->PH2 lr1e5 skip_thresh=$S ($TAG) ########## $(date)"
python adapt/test_tta.py --exp_name "UNET/ugda_isic_lr1e5_${TAG}" --adapter gated_global_descriptor_adaptor \
    --arch unet --pretrain history/UNET/prep_isic/prep_last_50.pth --data ph2 --ggda_mode full \
    --tta_lr 1e-5 --tta_steps 5 --trainable_affine_layers bn \
    --gda_lambda_ent 1.0 --gda_lambda_corr 1.0 --gda_lambda_global 1.0 --gda_lambda_view 1.0 --gda_lambda_anchor 0.0 \
    --ggda_num_aug 4 --ggda_gate_skip_thresh "$S" --no_visualize || echo "[skip=$S] FAILED"
echo "########## UGDA_ISIC_SKIP_DONE $S ########## $(date)"
