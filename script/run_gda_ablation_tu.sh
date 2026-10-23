#!/bin/bash
# gated-GDA (proposal) ABLATION on TransUNet, ONE transfer x ONE ablation.
# Replicates the EXACT reported full-gated-GDA command per transfer, then flips one knob:
#   nogate -> --ggda_no_gate      (uniform per-descriptor reliability weight w_k=1; all loss terms kept)
#   nosdm  -> --gda_lambda_corr 0 (drop the SDM / signed-distance<->seg consistency loss)
# usage: bash script/run_gda_ablation_tu.sh <src> <nogate|nosdm>
SRC=$1; ABL=$2
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-5000}
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; echo "[guard] free=${free}MB < ${THRESH}MB, wait..."; sleep 30; done; }

# --- per-transfer: prep ckpt, target data, eval flags, exp dir (matches the reported cell) ---
case "$SRC" in
  isic)     PREP=history/prep_isic_p1init/prep_last_50.pth;     TGT=ph2;        EVAL=""; EXP="TU_CMP/gdaabl_${ABL}_isic_to_ph2";;
  tn3k)     PREP=history/prep_tn3k_p1init/prep_last_50.pth;     TGT=ddti;       EVAL=""; EXP="TU_CMP/gdaabl_${ABL}_tn3k_to_ddti";;
  shenzhen) PREP=history/prep_shenzhen_p1init/prep_last_50.pth; TGT=montgomery; EVAL=""; EXP="TU_CMP/gdaabl_${ABL}_shenzhen_to_montgomery";;
  crag)     PREP=history/prep_crag_p1init/prep_last_50.pth;     TGT=glas;       EVAL=""; EXP="TU_CMP/gdaabl_${ABL}_crag_to_glas";;
  mmwhs)    PREP=history/prep_mmwhs_mr_p1init/prep_last_50.pth; TGT=mmwhs_ct3d; EVAL="--eval_3d"; EXP="3D/mmwhs_t_gdaabl_${ABL}";;
  lits)     PREP=history/prep_lits_p1init/prep_last_25.pth;     TGT=3d-ircadb;  EVAL="--eval_3d --no-ircad_liver_only"; EXP="3D/lits_t_gdaabl_${ABL}";;
  *) echo "unknown src $SRC"; exit 1;;
esac

# --- ablation knob ---
case "$ABL" in
  nogate) ABLFLAGS="--gda_lambda_corr 1 --ggda_no_gate";;   # uniform w_k, SDM kept
  nosdm)  ABLFLAGS="--gda_lambda_corr 0";;                  # gate kept, SDM dropped
  *) echo "unknown ablation $ABL (use nogate|nosdm)"; exit 1;;
esac

# --- idempotent: skip if a valid result already exists (safe to re-run the whole batch) ---
if grep -qE "SEGMENTATION ->|3D Dice \(mean" "history/$EXP/tta_test_log.txt" 2>/dev/null; then
  echo "###### GDA-ABL_SKIP $ABL $SRC (already has result) ###### $(date)"
  echo "###### GDA-ABL_DONE $ABL $SRC skip ###### $(date)"; exit 0
fi

COMMON="--arch transunet --trainable_affine_layers ln gn --tta_lr 1e-5 --no_visualize \
  --adapter gated_global_descriptor_adaptor --ggda_mode full --tta_steps 5 \
  --gda_lambda_ent 1 --gda_lambda_global 1 --gda_lambda_view 1 --gda_lambda_anchor 0 \
  --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1"

guard; echo "###### GDA-ABL $ABL  $SRC->$TGT ###### $(date)"
python adapt/test_tta.py --exp_name "$EXP" --pretrain "$PREP" --data "$TGT" $EVAL $COMMON $ABLFLAGS \
  || echo "[gdaabl $ABL $SRC->$TGT] FAILED"
echo "###### GDA-ABL_DONE $ABL $SRC $TGT ###### $(date)"
