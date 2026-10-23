#!/bin/bash
# Reliability-gate SIGNAL ablation of the full proposal (gated-GDA), TransUNet, 3D CT tracks.
# Base = headline proposal (full: ent+sdf+gated-global+view, anchor 0). Each variant NEUTRALIZES one gate signal
# via the existing gate knobs (no code change): heuristic weight w = f_u*f_i*f_c gated by validity checks.
#   nounc   --ggda_gate_u_scale 1e9      -> f_u = exp(-unc/u_scale) ~ 1   (drop uncertainty)
#   noinst  --ggda_gate_i_scale 1e9      -> f_i = exp(-inst/i_scale) ~ 1  (drop aug-instability / stability)
#   nodisag --ggda_gate_disagree_max 1e9 -> disagreement never invalidates a descriptor (drop teacher-student disagreement)
# usage: bash script/run_gate_ablation.sh <mmwhs|lits> <nounc|noinst|nodisag>
TRACK=$1; SIG=$2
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
case "$SIG" in
  nounc)   GATE="--ggda_gate_u_scale 1000000";;
  noinst)  GATE="--ggda_gate_i_scale 1000000";;
  nodisag) GATE="--ggda_gate_disagree_max 1000000";;
  *) echo "unknown signal $SIG"; exit 1;;
esac
EXP=history/3D/${TRACK}_t_gateabl_${SIG}
if grep -qE "3D Dice \(mean" "$EXP/tta_test_log.txt" 2>/dev/null; then
  echo "### GATE_SKIP $TRACK $SIG (has result)"; echo "### GATE_DONE $TRACK $SIG skip"; exit 0; fi

guard; echo "### GATE $TRACK $SIG $(date)"
python adapt/test_tta.py --exp_name "3D/${TRACK}_t_gateabl_${SIG}" --adapter gated_global_descriptor_adaptor --arch transunet \
  --trainable_affine_layers ln gn --tta_lr 1e-5 --tta_steps 5 --output_class 2 \
  --pretrain "$PREP" --data "$TGT" $EVAL --ggda_mode full \
  --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 --gda_lambda_view 1 --gda_lambda_anchor 0 \
  --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 $GATE --no_visualize || echo "[gate $TRACK $SIG] FAILED"
echo "### GATE_DONE $TRACK $SIG $(date)"
