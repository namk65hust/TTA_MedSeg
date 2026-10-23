#!/bin/bash
# CT->MR TransUNet: run ONE method's 3D eval on the MR target (mmwhs_mr3d), using the CT source models.
# Mirrors the MR->CT 3D configs (LN+GN, tta_lr 1e-5, 5 steps, --eval_3d), target flipped to MR.
# usage: bash script/run_ct2mr_eval.sh <phase1_noadapt|tent|sar|shape_moment|grata|pttea|detta|shapedict|prepnoadapt|gatedgda>
M=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-6000}
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; echo "[guard] free=${free}MB<${THRESH}, wait"; sleep 30; done; }

P1=history/transunet_mmwhs_ct_stage1/last_epoch_40.pth
PREP=history/prep_mmwhs_ct_p1init/prep_last_50.pth
ENERGY=history/UNET/energy_tu_mmwhs_ctsrc/energy_last.pth
DEY=history/deynet_mmwhs_ct/deynet_last_40.pth
SDICT=history/shapedict_tu_mmwhs_ctsrc/shapedict_last_50.pth

case "$M" in
  phase1_noadapt) ADAPTER=noadapt_phase1;                 PRE=$P1;   EXTRA="--noadapt_batchstat";;
  tent)           ADAPTER=tent_phase1;                    PRE=$P1;   EXTRA="";;
  sar)            ADAPTER=sar_phase1;                      PRE=$P1;   EXTRA="";;
  shape_moment)   ADAPTER=shape_moment_phase1;            PRE=$P1;   EXTRA="";;
  grata)          ADAPTER=grata_phase1;                   PRE=$P1;   EXTRA="";;
  pttea)          ADAPTER=pttea_phase1;                   PRE=$P1;   EXTRA="--pttea_energy_dir $ENERGY --pttea_patch_size 14";;
  detta)          ADAPTER=detta_phase1;                   PRE=$DEY;  EXTRA="";;
  shapedict)      ADAPTER=shape_dict_phase1;              PRE=$SDICT; EXTRA="";;
  prepnoadapt)    ADAPTER=gated_global_descriptor_adaptor; PRE=$PREP; EXTRA="--ggda_mode source_only";;
  gatedgda)       ADAPTER=gated_global_descriptor_adaptor; PRE=$PREP; EXTRA="--ggda_mode full --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 --gda_lambda_view 1 --gda_lambda_anchor 0 --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1";;
  *) echo "unknown method $M"; exit 1;;
esac
[ -f "$PRE" ] || { echo "[$M] source ckpt $PRE missing -> abort"; echo "### CT2MR_EVAL_DONE $M abort"; exit 1; }
EXP=history/3D/mmwhs_ct2mr_t_$M
if grep -qE "3D Dice \(mean" "$EXP/tta_test_log.txt" 2>/dev/null; then
  echo "### CT2MR_EVAL_SKIP $M (has result)"; echo "### CT2MR_EVAL_DONE $M skip"; exit 0; fi

guard; echo "### CT2MR_EVAL $M $(date)"
python adapt/test_tta.py --exp_name "3D/mmwhs_ct2mr_t_$M" --adapter $ADAPTER --arch transunet \
  --trainable_affine_layers ln gn --tta_lr 1e-5 --tta_steps 5 --output_class 2 \
  --pretrain "$PRE" --data mmwhs_mr3d --eval_3d --no_visualize $EXTRA || echo "[ct2mr $M] FAILED"
echo "### CT2MR_EVAL_DONE $M $(date)"
