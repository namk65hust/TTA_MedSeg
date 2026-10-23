#!/bin/bash
# BlindCLS re-run: train BOTH old fg_ratio and new fg_ratio_label with
# cls_attention_mode=cls_reads_patches (blindCLS), att_loss=0, then phase2-noadapt on target.
# arg: track key {shenzhen,isic,crag,tn3k}  (LiTS already has both blindCLS -> reuse).
KEY=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
EVAL_FLAGS=""
case $KEY in
  shenzhen) SRC=shenzhen; TGT=montgomery; P1=history/transunet_shenzhen_stage1/last_epoch_100.pth; OTHR=0.1 ;;
  isic)     SRC=isic; TGT=ph2; P1=history/transunet_isic_stage1/last_epoch_101.pth; OTHR=0.5; EVAL_FLAGS="--ph2_test" ;;
  crag)     SRC=crag; TGT=glas; P1=history/transunet_crag_stage1/last_epoch_101.pth; OTHR=0.2 ;;
  tn3k)     SRC=tn3k; TGT=ddti; P1=history/transunet_tn3k_stage1/last_epoch_101.pth; OTHR=0.5 ;;
  *) echo "unknown $KEY"; exit 1 ;;
esac

# --- OLD fg_ratio, blindCLS ---
PA=tu_${KEY}_phase2_fgratio_blind
echo "########## [$KEY] TRAIN fg_ratio blindCLS (thr $OTHR) ########## $(date)"
python train_transunet_phase2.py --exp_name "$PA" --data "$SRC" --stage1_pth "$P1" \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold "$OTHR" \
    --cls_weight 0.5 --base_lr 1e-5 --att_loss 0 \
    --train_mode_params full --cls_attention_mode cls_reads_patches --epoch 20 --save_interval 20 --num_workers 6
CA=$(ls -t history/*/"$PA"/last_epoch_20.pth 2>/dev/null | head -1)
echo "########## [$KEY] EVAL fg_ratio blindCLS on $TGT ########## $(date)"
python adapt/test_tta.py --exp_name "exp_${KEY}_p2noadapt_fgratio_blind" --adapter noadapt_phase2 \
    --pretrain "$CA" --data "$TGT" \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold "$OTHR" --no_visualize $EVAL_FLAGS || echo "[$KEY] fgratio eval FAILED"

# --- NEW fg_ratio_label, blindCLS ---
PB=tu_${KEY}_phase2_fgratiolabel_blind
echo "########## [$KEY] TRAIN fg_ratio_label blindCLS ########## $(date)"
python train_transunet_phase2.py --exp_name "$PB" --data "$SRC" --stage1_pth "$P1" \
    --cls_label_source fg_ratio_label \
    --cls_weight 0.5 --base_lr 1e-5 --att_loss 0 \
    --train_mode_params full --cls_attention_mode cls_reads_patches --epoch 20 --save_interval 20 --num_workers 6
CB=$(ls -t history/*/"$PB"/last_epoch_20.pth 2>/dev/null | head -1)
echo "########## [$KEY] EVAL fg_ratio_label blindCLS on $TGT ########## $(date)"
python adapt/test_tta.py --exp_name "exp_${KEY}_p2noadapt_fgratiolabel_blind" --adapter noadapt_phase2 \
    --pretrain "$CB" --data "$TGT" --cls_label_source fg_ratio_label --no_visualize $EVAL_FLAGS || echo "[$KEY] fgrlabel eval FAILED"

echo "########## BLINDCLS_TRACK_DONE $KEY ########## $(date)"
