#!/bin/bash
# shape_moment correlation-weight sweep for one track: (lambda_mask,lambda_cls,lambda_corr)
# = (1,1,0), (1,1,5), (1,1,10). CORR_FG_WEIGHT=1.0 so the correlation term is ACTIVE
# (0.5 would be gradient-free). Prior computed once per track. arg: {shenzhen,isic,crag,tn3k,lits}
KEY=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CORR_FG_WEIGHT=1.0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
EVAL_FLAGS=""
case $KEY in
  shenzhen) SRC=shenzhen; TGT=montgomery; CKPT=history/7_5/tu_shenzhen_phase2_fgratio01_seeCLS/last_epoch_20.pth; OTHR=0.1 ;;
  isic)     SRC=isic; TGT=ph2; CKPT=history/6_29/tu_phase2_fgratio_seeCLS_lr1e5_clsw0p5/last_epoch_20.pth; OTHR=0.5; EVAL_FLAGS="--ph2_test" ;;
  crag)     SRC=crag; TGT=glas; CKPT=history/7_4/tu_crag_phase2_fgratio_seeCLS_lr1e5_clsw0p5_thr0p2/last_epoch_20.pth; OTHR=0.2 ;;
  tn3k)     SRC=tn3k; TGT=ddti; CKPT=history/6_30/tu_tn3k_phase2_fgratio_seeCLS_lr1e5_clsw0p5/last_epoch_20.pth; OTHR=0.5 ;;
  lits)     SRC=lits; TGT=3d-ircadb; CKPT=history/7_5/tu_lits_phase2_fgratio015_blindCLS_gray/last_epoch_10.pth; OTHR=0.15; EVAL_FLAGS="--eval_3d" ;;
  *) echo "unknown $KEY"; exit 1 ;;
esac

echo "########## [$KEY] source shape prior ($SRC) ########## $(date)"
read SR SD < <(python script/build_shape_prior.py "$SRC" 400)
echo "[$KEY] SHAPE_R=$SR SHAPE_D=$SD"
export SHAPE_R=$SR SHAPE_D=$SD

for LC in 0 5 10; do
  echo "########## [$KEY] shape_moment (1,1,$LC) on $TGT ########## $(date)"
  python adapt/test_tta.py --exp_name "exp_${KEY}_p3_shape_m1c1corr${LC}" --adapter shape_moment \
      --pretrain "$CKPT" --data "$TGT" \
      --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold "$OTHR" \
      --lambda_mask 1 --lambda_cls 1 --lambda_att 0 --lambda_corr "$LC" --lambda_dual 0 \
      --tta_steps 5 --trainable_affine_layers ln gn --no_visualize $EVAL_FLAGS || echo "[$KEY corr$LC] FAILED"
done
echo "########## SHAPE_SWEEP_TRACK_DONE $KEY ########## $(date)"
