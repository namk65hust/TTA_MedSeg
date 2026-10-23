#!/bin/bash
# One Shenzhen->Montgomery gated-GDA (UNet) run with explicit reliability-gate params.
# args: <u_scale> <i_scale> <compat_min> <disagree_max> <skip_thresh> <tag>
# Fixed: --arch unet, ggda_mode full, tta_lr 1e-5, 5 steps, BN affine, batch-stat, lambdas 1/1/1/1/0, num_aug 4.
# Saves to history/UNET/gate_shen_<tag>/.
U=$1; I=$2; C=$3; D=$4; S=$5; TAG=$6
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-3500}
PREP=history/UNET/prep_shenzhen/prep_last_50.pth
echo "[guard] $(date) wait >=${THRESH}MB for gate_shen_$TAG ..."
while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' ')
  [ "${free:-0}" -ge "$THRESH" ] && break; sleep 30; done
KBN=""; [ "${KEEPBN:-0}" = "1" ] && KBN="--gda_keep_bn_stats"
echo "########## GATE-SHEN $TAG (u=$U i=$I compat=$C disagree=$D skip=$S) keepbn=${KEEPBN:-0} ########## $(date)"
python adapt/test_tta.py --exp_name "UNET/gate_shen_${TAG}" --adapter gated_global_descriptor_adaptor \
    --arch unet --pretrain "$PREP" --data montgomery --ggda_mode full \
    --tta_lr 1e-5 --tta_steps 5 --trainable_affine_layers bn \
    --gda_lambda_ent 1.0 --gda_lambda_corr 1.0 --gda_lambda_global 1.0 --gda_lambda_view 1.0 --gda_lambda_anchor 0.0 \
    --ggda_num_aug 4 \
    --ggda_gate_u_scale "$U" --ggda_gate_i_scale "$I" --ggda_gate_compat_min "$C" \
    --ggda_gate_disagree_max "$D" --ggda_gate_skip_thresh "$S" \
    $KBN --no_visualize || echo "[gate_shen $TAG] FAILED"
echo "########## GATE_SHEN_DONE $TAG ########## $(date)"
