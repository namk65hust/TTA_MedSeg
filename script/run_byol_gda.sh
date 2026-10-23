#!/bin/bash
# BYOL-GDA experiment on TransUNet 3D CT tracks. Base = full gated-GDA losses (ent+corr+gated-global+view),
# LN+GN, tta_lr 1e-5, 5 steps, CONTINUAL (accumulate over the target stream).
#   emacont : naive EMA teacher (m=0.99), continual, NO predictor/anchor  (the collapse baseline)
#   byol    : EMA teacher (m=0.99) + asymmetric predictor + leaky teacher->source anchor, continual (proposed)
# Compare vs the existing frozen-episodic gated-GDA (history/3D/{mmwhs,lits}_t_gatedgda).
# usage: bash script/run_byol_gda.sh <mmwhs|lits> <emacont|byol>
TRACK=$1; CFG=$2
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-6000}
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; echo "[guard] free=${free}MB<${THRESH}, wait"; sleep 30; done; }

case "$TRACK" in
  mmwhs) PREP=history/prep_mmwhs_mr_p1init/prep_last_50.pth; TGT=mmwhs_ct3d; EVAL="--eval_3d";;
  lits)  PREP=history/prep_lits_p1init/prep_last_25.pth;     TGT=3d-ircadb; EVAL="--eval_3d --no-ircad_liver_only";;
  *) echo "unknown track $TRACK"; exit 1;;
esac
case "$CFG" in
  emacont) VAR="--ggda_teacher_ema 0.99 --gda_continual";;
  byol)    VAR="--gda_byol --gda_byol_momentum 0.99 --gda_byol_teacher_anchor 0.01 --gda_continual";;
  *) echo "unknown cfg $CFG"; exit 1;;
esac
EXP=history/3D/${TRACK}_t_byolgda_${CFG}
if grep -qE "3D Dice \(mean" "$EXP/tta_test_log.txt" 2>/dev/null; then
  echo "### BYOL_SKIP $TRACK $CFG (has result)"; echo "### BYOL_DONE $TRACK $CFG skip"; exit 0; fi

guard; echo "### BYOL $TRACK $CFG $(date)"
python adapt/test_tta.py --exp_name "3D/${TRACK}_t_byolgda_${CFG}" --adapter gated_global_descriptor_adaptor --arch transunet \
  --trainable_affine_layers ln gn --tta_lr 1e-5 --tta_steps 5 --output_class 2 \
  --pretrain "$PREP" --data "$TGT" $EVAL --ggda_mode full \
  --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 --gda_lambda_view 1 --gda_lambda_anchor 0 \
  --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 $VAR --no_visualize || echo "[byol $TRACK $CFG] FAILED"
echo "### BYOL_DONE $TRACK $CFG $(date)"
