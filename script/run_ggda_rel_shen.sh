#!/bin/bash
# One Shenzhen->Montgomery gated-GDA (UNet) run varying the 5 OTHER reliability params
# (ent_thresh, min_fg, num_aug, descriptors, gn_min); the 5 HeuristicGate scale/threshold
# params are held at default. args: <ent_thresh> <min_fg> <num_aug> <descriptors> <gn_min> <tag>
# Fixed: --arch unet, ggda_mode full, tta_lr 1e-5, 5 steps, bn, batch-stat, lambdas 1/1/1/1/0.
# Saves to history/UNET/rel_shen_<tag>/.
ENT=$1; MINFG=$2; NAUG=$3; DESC=$4; GNMIN=$5; TAG=$6
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-3500}
PREP=history/UNET/prep_shenzhen/prep_last_50.pth
echo "[guard] $(date) wait >=${THRESH}MB for rel_shen_$TAG ..."
while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' ')
  [ "${free:-0}" -ge "$THRESH" ] && break; sleep 30; done
echo "########## REL-SHEN $TAG (ent=$ENT min_fg=$MINFG num_aug=$NAUG desc=$DESC gn_min=$GNMIN) ########## $(date)"
python adapt/test_tta.py --exp_name "UNET/rel_shen_${TAG}" --adapter gated_global_descriptor_adaptor \
    --arch unet --pretrain "$PREP" --data montgomery --ggda_mode full \
    --tta_lr 1e-5 --tta_steps 5 --trainable_affine_layers bn \
    --gda_lambda_ent 1.0 --gda_lambda_corr 1.0 --gda_lambda_global 1.0 --gda_lambda_view 1.0 --gda_lambda_anchor 0.0 \
    --gda_ent_thresh "$ENT" --gda_min_fg "$MINFG" --ggda_num_aug "$NAUG" --gda_descriptors "$DESC" --ggda_gate_gn_min "$GNMIN" \
    --ggda_gate_u_scale 2.0 --ggda_gate_i_scale 1.0 --ggda_gate_compat_min -0.5 --ggda_gate_disagree_max 15.0 --ggda_gate_skip_thresh 0.1 \
    --no_visualize || echo "[rel_shen $TAG] FAILED"
echo "########## REL_SHEN_DONE $TAG ########## $(date)"
