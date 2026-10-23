#!/bin/bash
# Compare OLD fg_ratio (binary >thr) vs NEW fg_ratio_label (10-class floor(fg*10)) in
# phase2-noadapt, att_loss=0. Trains fg_ratio_label fresh (matched config), evals both
# on the target. arg: track key {shenzhen,isic,crag,tn3k,lits}.
KEY=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
EXTRA_TRAIN=""; EVAL_FLAGS=""
case $KEY in
  shenzhen) SRC=shenzhen; TGT=montgomery; P1=history/transunet_shenzhen_stage1/last_epoch_100.pth; ATTN=full; EP=20;
            OLD=history/7_5/tu_shenzhen_phase2_fgratio01_seeCLS/last_epoch_20.pth; OTHR=0.1 ;;
  isic)     SRC=isic; TGT=ph2; P1=history/transunet_isic_stage1/last_epoch_101.pth; ATTN=full; EP=20;
            OLD=history/6_29/tu_phase2_fgratio_seeCLS_lr1e5_clsw0p5/last_epoch_20.pth; OTHR=0.5; EVAL_FLAGS="--ph2_test" ;;
  crag)     SRC=crag; TGT=glas; P1=history/transunet_crag_stage1/last_epoch_101.pth; ATTN=full; EP=20;
            OLD=history/7_4/tu_crag_phase2_fgratio_seeCLS_lr1e5_clsw0p5_thr0p2/last_epoch_20.pth; OTHR=0.2 ;;
  tn3k)     SRC=tn3k; TGT=ddti; P1=history/transunet_tn3k_stage1/last_epoch_101.pth; ATTN=full; EP=20;
            OLD=history/6_30/tu_tn3k_phase2_fgratio_seeCLS_lr1e5_clsw0p5/last_epoch_20.pth; OTHR=0.5 ;;
  lits)     SRC=lits; TGT=3d-ircadb; P1=history/transunet_lits_stage1_gray/last_epoch_50.pth; ATTN=cls_reads_patches; EP=10;
            OLD=history/7_5/tu_lits_phase2_fgratio015_blindCLS_gray/last_epoch_10.pth; OTHR=0.15;
            EXTRA_TRAIN="--lits_mask liver --lits_empty_weight 1.0"; EVAL_FLAGS="--eval_3d" ;;
  *) echo "unknown track $KEY"; exit 1 ;;
esac

P2=tu_${KEY}_phase2_fgratiolabel
echo "########## [$KEY] TRAIN fg_ratio_label ($SRC, $ATTN, ${EP}ep) ########## $(date)"
python train_transunet_phase2.py --exp_name "$P2" --data "$SRC" --stage1_pth "$P1" \
    --cls_label_source fg_ratio_label --cls_weight 0.5 --base_lr 1e-5 --att_loss 0 \
    --train_mode_params full --cls_attention_mode "$ATTN" --epoch "$EP" --save_interval "$EP" --num_workers 6 $EXTRA_TRAIN
NEW=$(ls -t history/*/"$P2"/last_epoch_${EP}.pth 2>/dev/null | head -1)
echo "[$KEY] new fg_ratio_label ckpt=$NEW"

echo "########## [$KEY] EVAL new fg_ratio_label on $TGT ########## $(date)"
python adapt/test_tta.py --exp_name "exp_${KEY}_p2noadapt_fgratiolabel" --adapter noadapt_phase2 \
    --pretrain "$NEW" --data "$TGT" --cls_label_source fg_ratio_label --no_visualize $EVAL_FLAGS || echo "[$KEY] NEW EVAL FAILED"

echo "########## [$KEY] EVAL old fg_ratio (thr $OTHR) on $TGT ########## $(date)"
python adapt/test_tta.py --exp_name "exp_${KEY}_p2noadapt_fgratio_old" --adapter noadapt_phase2 \
    --pretrain "$OLD" --data "$TGT" \
    --cls_label_source heuristic --cls_heuristic fg_ratio --cls_heuristic_threshold "$OTHR" --no_visualize $EVAL_FLAGS || echo "[$KEY] OLD EVAL FAILED"

echo "########## FGRLABEL_TRACK_DONE $KEY ########## $(date)"
