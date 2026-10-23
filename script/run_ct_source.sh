#!/bin/bash
# Train ONE CT source model for the CT->MR TransUNet track (warm-start from CT phase-1 best_model).
# Idempotent (skips if the output ckpt exists) + GPU-guarded. usage: bash script/run_ct_source.sh <prep|energy|deynet|shapedict>
MODEL=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-8000}
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; echo "[guard] free=${free}MB<${THRESH}, wait"; sleep 30; done; }
P1=history/transunet_mmwhs_ct_stage1/last_epoch_40.pth
[ -f "$P1" ] || { echo "[$MODEL] phase-1 CT ckpt $P1 missing -> abort"; exit 1; }

case "$MODEL" in
  prep)
    OUT=history/prep_mmwhs_ct_p1init/prep_last_50.pth
    [ -f "$OUT" ] && { echo "### CT_SRC_SKIP prep (exists)"; echo "### CT_SRC_DONE prep"; exit 0; }
    guard; echo "### CT_SRC prep $(date)"
    python train_prep.py --exp_name prep_mmwhs_ct_p1init --data mmwhs_ctsrc --target_data mmwhs_mr \
      --stage1_pth "$P1" --base_lr 0.01 --output_class 2 --batch_size 4 --epoch 50 --num_workers 8 \
      --grad_clip 10 --consis_weight 5 --lambda_global 1 --lambda_trans 1 || echo "[prep] FAILED";;
  energy)
    OUT=history/UNET/energy_tu_mmwhs_ctsrc/energy_last.pth
    [ -f "$OUT" ] && { echo "### CT_SRC_SKIP energy (exists)"; echo "### CT_SRC_DONE energy"; exit 0; }
    guard; echo "### CT_SRC energy $(date)"
    python train_energy_unet.py --arch transunet --data mmwhs_ctsrc --tag energy_tu \
      --stage1_pth "$P1" --epoch 50 --batch_size 8 --num_workers 8 || echo "[energy] FAILED";;
  deynet)
    OUT=history/deynet_mmwhs_ct/deynet_last_40.pth
    [ -f "$OUT" ] && { echo "### CT_SRC_SKIP deynet (exists)"; echo "### CT_SRC_DONE deynet"; exit 0; }
    guard; echo "### CT_SRC deynet $(date)"
    python train_deynet.py --exp_name deynet_mmwhs_ct --data mmwhs_ctsrc --stage1_pth "$P1" \
      --base_lr 1e-4 --lambda_de 1 --de_ramp_epochs 20 --output_class 2 --batch_size 4 --epoch 40 --num_workers 8 || echo "[deynet] FAILED";;
  shapedict)
    OUT=history/shapedict_tu_mmwhs_ctsrc/shapedict_last_50.pth
    [ -f "$OUT" ] && { echo "### CT_SRC_SKIP shapedict (exists)"; echo "### CT_SRC_DONE shapedict"; exit 0; }
    guard; echo "### CT_SRC shapedict $(date)"
    python train_shapedict_transunet.py --data mmwhs_ctsrc --stage1_pth "$P1" --output_class 2 \
      --batch_size 4 --dict_res 96 --max_masks 1500 --base_lr 1e-4 --beta 5 --epoch 50 --grad_clip 10 --num_workers 8 || echo "[shapedict] FAILED";;
  *) echo "unknown model $MODEL"; exit 1;;
esac
echo "### CT_SRC_DONE $MODEL $(date)"
