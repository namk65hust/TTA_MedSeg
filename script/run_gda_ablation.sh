#!/bin/bash
# gated-GDA (proposal) component ablation, ARCH-aware, 3D CT tracks.
# Replicates the reported full-gated-GDA command per (arch,transfer), flips one component:
#   nogate    --ggda_no_gate          (uniform per-descriptor reliability weight w_k=1)
#   noglobal  --gda_lambda_global 0   (drop the gated GLOBAL shape-descriptor prior = "SDM")
#   nosdf     --gda_lambda_corr 0     (drop the SDF<->seg consistency = "SDF")
# usage: bash script/run_gda_ablation.sh <transunet|unet> <mmwhs|lits> <nogate|noglobal|nosdf>
ARCH=$1; SRC=$2; ABL=$3
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-8000}
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; echo "[guard] free=${free}MB < ${THRESH}MB, wait..."; sleep 30; done; }

# --- arch: affine layers + short tag ---
case "$ARCH" in
  transunet) AFF="ln gn"; A=t;;
  unet)      AFF="bn";    A=u;;
  *) echo "unknown arch $ARCH"; exit 1;;
esac
# --- transfer: prep ckpt (per arch), target data, eval flags ---
case "$ARCH-$SRC" in
  transunet-mmwhs) PREP=history/prep_mmwhs_mr_p1init/prep_last_50.pth; TGT=mmwhs_ct3d; EVAL="--eval_3d"; DIR=mmwhs;;
  transunet-lits)  PREP=history/prep_lits_p1init/prep_last_25.pth;     TGT=3d-ircadb; EVAL="--eval_3d --no-ircad_liver_only"; DIR=lits;;
  unet-mmwhs)      PREP=history/UNET_PREP/mmwhs_mr/prep_last_50.pth;    TGT=mmwhs_ct3d; EVAL="--eval_3d"; DIR=mmwhs;;
  unet-lits)       PREP=history/UNET_PREP/lits/prep_last_25.pth;        TGT=3d-ircadb; EVAL="--eval_3d --no-ircad_liver_only"; DIR=lits;;
  *) echo "unknown arch-src $ARCH-$SRC"; exit 1;;
esac
EXP="3D/${DIR}_${A}_gdaabl_${ABL}"

# --- ablation knob (defaults full: global=1 corr=1, gate on) ---
LG=1; LC=1; NOGATE=""
case "$ABL" in
  nogate)   NOGATE="--ggda_no_gate";;
  noglobal) LG=0;;
  nosdf)    LC=0;;
  *) echo "unknown ablation $ABL (nogate|noglobal|nosdf)"; exit 1;;
esac

# --- idempotent skip ---
if grep -qE "3D Dice \(mean|SEGMENTATION ->" "history/$EXP/tta_test_log.txt" 2>/dev/null; then
  echo "###### GDA-ABL2_SKIP $ARCH $SRC $ABL (already has result) ###### $(date)"
  echo "###### GDA-ABL2_DONE $ARCH $SRC $ABL skip ###### $(date)"; exit 0
fi

guard; echo "###### GDA-ABL2 $ARCH $SRC $ABL ###### $(date)"
python adapt/test_tta.py --exp_name "$EXP" --adapter gated_global_descriptor_adaptor --arch "$ARCH" \
  --trainable_affine_layers $AFF --tta_lr 1e-5 --no_visualize \
  --pretrain "$PREP" --data "$TGT" $EVAL \
  --ggda_mode full --tta_steps 5 \
  --gda_lambda_ent 1 --gda_lambda_corr $LC --gda_lambda_global $LG --gda_lambda_view 1 --gda_lambda_anchor 0 \
  --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 $NOGATE \
  || echo "[gdaabl2 $ARCH $SRC $ABL] FAILED"
echo "###### GDA-ABL2_DONE $ARCH $SRC $ABL ###### $(date)"
