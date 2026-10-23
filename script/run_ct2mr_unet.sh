#!/bin/bash
# CT->MR UNet track: train CT-source ResNet50-UNet models + run 3D eval on the MR target.
# Mirrors the CT->MR TransUNet track (run_ct_source.sh + run_ct2mr_eval.sh) on the CNN backbone.
#   source key : mmwhs_ctsrc  (train ct_train, 8400 slices; val ct_val)
#   target     : mmwhs_mr3d   (--eval_3d, 4 MR NIfTI whole-heart volumes, binary)
#   adaptation : BN affine, tta_lr 1e-5, 5 steps, episodic  (UNet has no LN/GN)
# Idempotent (skips finished jobs) + GPU-mem guarded. usage: bash script/run_ct2mr_unet.sh <job>
#   train jobs : train_p1 train_prep train_energy train_deynet train_shapedict
#   eval  jobs : phase1_noadapt tent sar shape_moment grata prepnoadapt gatedgda detta pttea shapedict
M=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-6000}
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; echo "[guard] free=${free}MB<${THRESH}MB, wait 30s"; sleep 30; done; }
waitfor(){ local f="$1"; while [ ! -f "$f" ]; do echo "[wait] dep $f not ready, sleep 60s"; sleep 60; done; }

P1=history/UNET/mmwhs_ctsrc/best_model.pth
P1DONE=history/UNET/mmwhs_ctsrc/last_epoch_40.pth   # phase-1 fully-finished marker
PREP=history/UNET_PREP/mmwhs_ctsrc/prep_last_50.pth
ENERGY=history/UNET/energy_mmwhs_ctsrc/energy_last.pth
DEY=history/UNET/deynet_mmwhs_ctsrc/deynet_last_40.pth
SDICT=history/UNET/shapedict_mmwhs_ctsrc/shapedict_last_50.pth

# ---------------------------------------------------------------- training jobs
case "$M" in
  train_p1)
    [ -f history/UNET/mmwhs_ctsrc/last_epoch_40.pth ] && { echo "### SKIP train_p1 (exists)"; echo "### DONE $M"; exit 0; }
    guard; echo "### TRAIN phase-1 $(date)"
    python train_unet.py --data mmwhs_ctsrc --output_class 2 --batch_size 16 --epoch 40 --num_workers 8 \
      || { echo "[train_p1] FAILED"; exit 1; }
    echo "### DONE $M $(date)"; exit 0;;
  train_prep)
    [ -f "$PREP" ] && { echo "### SKIP train_prep (exists)"; echo "### DONE $M"; exit 0; }
    waitfor "$P1"; guard; echo "### TRAIN prep $(date)"
    python train_prep_unet.py --data mmwhs_ctsrc --target_data mmwhs_mr --stage1_pth "$P1" \
      --base_lr 0.01 --output_class 2 --batch_size 16 --epoch 50 --num_workers 8 \
      --grad_clip 10 --consis_weight 5 --lambda_global 1 --lambda_trans 1 \
      || { echo "[train_prep] FAILED"; exit 1; }
    echo "### DONE $M $(date)"; exit 0;;
  train_energy)
    [ -f "$ENERGY" ] && { echo "### SKIP train_energy (exists)"; echo "### DONE $M"; exit 0; }
    waitfor "$P1DONE"; guard; echo "### TRAIN energy $(date)"
    python train_energy_unet.py --arch unet --data mmwhs_ctsrc --tag energy --stage1_pth "$P1" \
      --output_class 2 --epoch 100 --batch_size 8 --num_workers 8 \
      || { echo "[train_energy] FAILED"; exit 1; }
    echo "### DONE $M $(date)"; exit 0;;
  train_deynet)
    [ -f "$DEY" ] && { echo "### SKIP train_deynet (exists)"; echo "### DONE $M"; exit 0; }
    waitfor "$P1DONE"; guard; echo "### TRAIN deynet $(date)"
    python train_deynet_unet.py --data mmwhs_ctsrc --stage1_pth "$P1" \
      --base_lr 1e-4 --lambda_de 1 --de_ramp_epochs 20 --output_class 2 --batch_size 8 --epoch 40 --num_workers 8 \
      || { echo "[train_deynet] FAILED"; exit 1; }
    echo "### DONE $M $(date)"; exit 0;;
  train_shapedict)
    [ -f "$SDICT" ] && { echo "### SKIP train_shapedict (exists)"; echo "### DONE $M"; exit 0; }
    waitfor "$P1DONE"; guard; echo "### TRAIN shapedict $(date)"
    python train_shapedict_unet.py --data mmwhs_ctsrc --stage1_pth "$P1" --output_class 2 \
      --batch_size 8 --dict_res 96 --max_masks 1500 --base_lr 1e-3 --beta 5 --epoch 50 --num_workers 8 \
      || { echo "[train_shapedict] FAILED"; exit 1; }
    echo "### DONE $M $(date)"; exit 0;;
esac

# ---------------------------------------------------------------- eval jobs
case "$M" in
  phase1_noadapt) ADAPTER=noadapt_phase1;                  PRE=$P1;    DEP=$P1;     EXTRA="--noadapt_batchstat";;
  tent)           ADAPTER=tent_phase1;                     PRE=$P1;    DEP=$P1;     EXTRA="";;
  sar)            ADAPTER=sar_phase1;                       PRE=$P1;    DEP=$P1;     EXTRA="";;
  shape_moment)   ADAPTER=shape_moment_phase1;             PRE=$P1;    DEP=$P1;     EXTRA="";;
  grata)          ADAPTER=grata_phase1;                     PRE=$P1;    DEP=$P1;     EXTRA="";;
  detta)          ADAPTER=detta_phase1;                     PRE=$DEY;   DEP=$DEY;    EXTRA="";;
  pttea)          ADAPTER=pttea_phase1;                     PRE=$P1;    DEP=$ENERGY; EXTRA="--pttea_energy_dir $ENERGY --pttea_patch_size 14";;
  shapedict)      ADAPTER=shape_dict_phase1;                PRE=$SDICT; DEP=$SDICT;  EXTRA="";;
  prepnoadapt)    ADAPTER=gated_global_descriptor_adaptor;  PRE=$PREP;  DEP=$PREP;   EXTRA="--ggda_mode source_only";;
  gatedgda)       ADAPTER=gated_global_descriptor_adaptor;  PRE=$PREP;  DEP=$PREP;   EXTRA="--ggda_mode full --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 --gda_lambda_view 1 --gda_lambda_anchor 0 --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1";;
  *) echo "unknown job $M"; exit 1;;
esac

EXP=history/3D/mmwhs_ct2mr_u_$M
if grep -qE "3D Dice \(mean" "$EXP/tta_test_log.txt" 2>/dev/null; then
  echo "### EVAL_SKIP $M (has result)"; echo "### DONE $M skip"; exit 0; fi
waitfor "$DEP"; guard; echo "### EVAL $M $(date)"
python adapt/test_tta.py --exp_name "3D/mmwhs_ct2mr_u_$M" --adapter $ADAPTER --arch unet \
  --trainable_affine_layers bn --tta_lr 1e-5 --tta_steps 5 --output_class 2 --batch_size 64 \
  --pretrain "$PRE" --data mmwhs_mr3d --eval_3d --no_visualize $EXTRA \
  || { echo "[eval $M] FAILED"; exit 1; }
echo "### DONE $M $(date)"
