#!/bin/bash
# Baseline: shape_moment TTA on the PHASE-1 vanilla TransUNet (seg loss only).
# Computes the source shape prior, then adapts the phase-1 checkpoint on the target.
# arg: track key {shenzhen,isic,crag,tn3k,lits}
KEY=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
EVAL_FLAGS=""
case $KEY in
  shenzhen) SRC=shenzhen; TGT=montgomery; P1=history/transunet_shenzhen_stage1/last_epoch_100.pth ;;
  isic)     SRC=isic; TGT=ph2; P1=history/transunet_isic_stage1/last_epoch_101.pth; EVAL_FLAGS="--ph2_test" ;;
  crag)     SRC=crag; TGT=glas; P1=history/transunet_crag_stage1/last_epoch_101.pth ;;
  tn3k)     SRC=tn3k; TGT=ddti; P1=history/transunet_tn3k_stage1/last_epoch_101.pth ;;
  lits)     SRC=lits; TGT=3d-ircadb; P1=history/transunet_lits_stage1_gray/last_epoch_50.pth; EVAL_FLAGS="--eval_3d" ;;
  *) echo "unknown $KEY"; exit 1 ;;
esac

echo "########## [$KEY] source shape prior ($SRC) ########## $(date)"
read SR SD < <(python script/build_shape_prior.py "$SRC" 400)
echo "[$KEY] SHAPE_R=$SR SHAPE_D=$SD"
export SHAPE_R=$SR SHAPE_D=$SD

echo "########## [$KEY] PHASE-1 shape_moment on $TGT ########## $(date)"
python adapt/test_tta.py --exp_name "exp_${KEY}_p1_shape_moment" --adapter shape_moment_phase1 \
    --checkpoint "$P1" --data "$TGT" --cls_label_source none \
    --tta_steps 5 --trainable_affine_layers ln gn --no_visualize $EVAL_FLAGS || echo "[$KEY] FAILED"

echo "########## SHAPE_P1_TRACK_DONE $KEY ########## $(date)"
