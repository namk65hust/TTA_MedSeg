#!/bin/bash
# Harmful-adaptation ablation (TransUNet, per-volume 3D Dice). Identical ckpt/steps/lr/affine for all
# configs; only the SDM weighting scheme (the --ggda_mode) differs. --ggda_gate_skip_thresh 0 -> every
# valid slice gets exactly 5 steps in all configs (no reliability-skip changes the adaptation regime).
#   source_only     = prepared source, NO adaptation (baseline for g_i)
#   ungated_global  = uniform SDM (global term only, uniform weights)
#   gated_global    = reliability-weighted SDM (global term only, gated)
#   full            = full proposal (entropy + SDF + gated-global + view)
# usage: bash script/run_harm_ablation.sh <mmwhs|lits> <source_only|ungated_global|gated_global|full>
TRACK=$1; CFG=$2
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-7000}
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; echo "[guard] free=${free}MB<${THRESH}, wait"; sleep 30; done; }
case "$TRACK" in
  mmwhs) PREP=history/prep_mmwhs_mr_p1init/prep_last_50.pth; TGT=mmwhs_ct3d; EVAL="--eval_3d";;
  lits)  PREP=history/prep_lits_p1init/prep_last_25.pth;     TGT=3d-ircadb; EVAL="--eval_3d --no-ircad_liver_only";;
  *) echo "unknown track $TRACK"; exit 1;;
esac
EXP=3D/harm_${TRACK}_${CFG}
if grep -qE "3D Dice \(mean" "history/$EXP/tta_test_log.txt" 2>/dev/null; then
  echo "### HARM_SKIP $TRACK $CFG (has result)"; echo "### HARM_DONE $TRACK $CFG skip"; exit 0; fi
guard; echo "### HARM $TRACK $CFG $(date)"
python adapt/test_tta.py --exp_name "$EXP" --adapter gated_global_descriptor_adaptor --arch transunet \
  --trainable_affine_layers ln gn --tta_lr 1e-5 --tta_steps 5 --output_class 2 \
  --pretrain "$PREP" --data "$TGT" $EVAL --ggda_mode "$CFG" \
  --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 --gda_lambda_view 1 --gda_lambda_anchor 0 \
  --ggda_num_aug 4 --ggda_gate_skip_thresh 0 --no_visualize || echo "[harm $TRACK $CFG] FAILED"
echo "### HARM_DONE $TRACK $CFG $(date)"
