#!/bin/bash
# gated-GDA hyperparameter + preparation-loss ablation on TransUNet, ONE track x ONE job.
# Tracks: mmwhs (MRI->CT, mmwhs_ct3d) | lits (LiTS->IRCADb, 3d-ircadb). All 3D, LN+GN, tta_lr 1e-5, 5 steps.
# Baseline point (tau_ent 0.5 / M 4 / anchor 0 / bs 1) already exists as history/3D/{mmwhs,lits}_t_gatedgda.
# usage: bash script/run_gda_abl.sh <mmwhs|lits> <job>
#   hyperparam evals: tau01 tau02 tau03 tau04 | m1 m8 | anc0p1 anc1 | bs2 bs4
#   prep trainings  : train_prep_nosdf train_prep_nogdm train_prep_noaug
#   prep evals      : prep_nosdf prep_nogdm prep_noaug   (gated-GDA on the ablated prep model)
TRACK=$1; JOB=$2
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-5000}
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; echo "[guard] free=${free}MB<${THRESH}, wait"; sleep 30; done; }
waitfor(){ local f="$1"; local n=0; while [ ! -f "$f" ]; do echo "[wait] dep $f (${n}m)"; sleep 60; n=$((n+1)); [ $n -gt 240 ] && { echo "[wait] TIMEOUT $f"; return 1; }; done; }

case "$TRACK" in
  mmwhs) BASEPREP=history/prep_mmwhs_mr_p1init/prep_last_50.pth; TGT=mmwhs_ct3d; EVAL="--eval_3d"; EXP=3D/mmwhs_t_gdaabl2
         PSTAGE1=history/transunet_mmwhs_mr_stage1/last_epoch_40.pth; PDATA="--data mmwhs_mr --target_data mmwhs_ct"; PEP=50; PBS=4; PDIR=prep_mmwhs_mr;;
  lits)  BASEPREP=history/prep_lits_p1init/prep_last_25.pth; TGT=3d-ircadb; EVAL="--eval_3d --no-ircad_liver_only"; EXP=3D/lits_t_gdaabl2
         PSTAGE1=history/transunet_lits_stage1_gray/last_epoch_50.pth; PDATA="--data lits --lits_mask liver"; PEP=25; PBS=8; PDIR=prep_lits;;
  *) echo "unknown track $TRACK"; exit 1;;
esac
COMMON="--arch transunet --trainable_affine_layers ln gn --tta_lr 1e-5 --tta_steps 5 --no_visualize \
  --adapter gated_global_descriptor_adaptor --ggda_mode full \
  --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 --gda_lambda_view 1 \
  --ggda_gate_skip_thresh 0.1 --output_class 2"

# ---- prep-loss ablation TRAINING jobs ----
case "$JOB" in
  train_prep_nosdf|train_prep_nogdm|train_prep_noaug)
    ABL=${JOB#train_prep_}; OUTDIR=history/${PDIR}_${ABL}; OUT=$OUTDIR/prep_last_${PEP}.pth
    [ -f "$OUT" ] && { echo "### SKIP $TRACK $JOB (exists)"; echo "### DONE $TRACK $JOB"; exit 0; }
    case "$ABL" in
      nosdf) LOSSFLAG="--consis_weight 0";;   # drop SDF regression (lambda_sdf)
      nogdm) LOSSFLAG="--lambda_global 0";;   # drop global shape-descriptor (GDM)
      noaug) LOSSFLAG="--lambda_trans 0";;    # drop transform/augmentation consistency
    esac
    waitfor "$PSTAGE1" || exit 1; guard; echo "### TRAIN_PREP $TRACK $ABL $(date)"
    python train_prep.py --exp_name ${PDIR}_${ABL} $PDATA --stage1_pth "$PSTAGE1" \
      --base_lr 0.01 --output_class 2 --batch_size $PBS --epoch $PEP --grad_clip 10 \
      --consis_weight 5 --lambda_global 1 --lambda_trans 1 $LOSSFLAG \
      || { echo "[train_prep $TRACK $ABL] FAILED"; exit 1; }
    echo "### DONE $TRACK $JOB $(date)"; exit 0;;
esac

# ---- eval jobs: choose swept knobs (exactly one differs from baseline) + prep ckpt ----
PREP=$BASEPREP; DEP=$BASEPREP
KN_TAU=0.5; KN_M=4; KN_ANC=0; KN_BS=1
case "$JOB" in
  tau01) KN_TAU=0.1;; tau02) KN_TAU=0.2;; tau03) KN_TAU=0.3;; tau04) KN_TAU=0.4;;
  m1) KN_M=1;; m8) KN_M=8;;
  anc0p1) KN_ANC=0.1;; anc1) KN_ANC=1;;
  bs2) KN_BS=2;; bs4) KN_BS=4;;
  prep_nosdf|prep_nogdm|prep_noaug)
    ABL=${JOB#prep_}; PREP=history/${PDIR}_${ABL}/prep_last_${PEP}.pth; DEP=$PREP;;
  *) echo "unknown job $JOB"; exit 1;;
esac
KNOBS="--gda_ent_thresh $KN_TAU --ggda_num_aug $KN_M --gda_lambda_anchor $KN_ANC --tta_batch_slices $KN_BS"
OUT=history/${EXP}_${JOB}
if grep -qE "3D Dice \(mean" "$OUT/tta_test_log.txt" 2>/dev/null; then
  echo "### SKIP $TRACK $JOB (has result)"; echo "### DONE $TRACK $JOB"; exit 0; fi
waitfor "$DEP" || exit 1; guard; echo "### EVAL $TRACK $JOB  ($KNOBS) $(date)"
python adapt/test_tta.py --exp_name "${EXP}_${JOB}" --pretrain "$PREP" --data "$TGT" $EVAL $COMMON $KNOBS \
  || { echo "[eval $TRACK $JOB] FAILED"; exit 1; }
echo "### DONE $TRACK $JOB $(date)"
