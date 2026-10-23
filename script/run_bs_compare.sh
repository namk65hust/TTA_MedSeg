#!/bin/bash
# Batch-size comparison: Proposal (gated-GDA) vs GraTa on MRI->CT TransUNet, one (method,bs) cell.
# 3D eval (mmwhs_ct3d), LN+GN affine, tta_lr 1e-5, 5 steps. --tta_batch_slices = TTA adaptation batch.
# gated-GDA adapts the PREP model; GraTa adapts the phase-1 model (each on its correct source).
# usage: bash script/run_bs_compare.sh <gatedgda|grata> <1|2|4|8|16>
M=$1; BS=$2
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
COMMON="--arch transunet --trainable_affine_layers ln gn --tta_lr 1e-5 --tta_steps 5 \
  --output_class 2 --data mmwhs_ct3d --eval_3d --no_visualize --tta_batch_slices $BS"
case "$M" in
  gatedgda) ADAPTER=gated_global_descriptor_adaptor; PRE=history/prep_mmwhs_mr_p1init/prep_last_50.pth
            EXTRA="--ggda_mode full --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 --gda_lambda_view 1 --gda_lambda_anchor 0 --gda_ent_thresh 0.5 --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1";;
  grata)    ADAPTER=grata_phase1; PRE=history/transunet_mmwhs_mr_stage1/last_epoch_40.pth; EXTRA="";;
  *) echo "unknown method $M"; exit 1;;
esac
EXP=history/3D/bscmp_${M}_bs${BS}
if grep -qE "3D Dice \(mean" "$EXP/tta_test_log.txt" 2>/dev/null; then
  echo "### SKIP $M bs$BS (has result)"; echo "### DONE $M bs$BS"; exit 0; fi
echo "### RUN $M bs$BS $(date)"
python adapt/test_tta.py --exp_name "3D/bscmp_${M}_bs${BS}" --adapter $ADAPTER --pretrain "$PRE" $COMMON $EXTRA \
  && echo "### DONE $M bs$BS $(date)" || echo "### FAILED $M bs$BS (see log; likely OOM) $(date)"
