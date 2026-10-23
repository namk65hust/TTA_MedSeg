#!/bin/bash
# PTEA (ICCV2025) on the TransUNet phase-1 model, ONE src->tgt.
# Trains the TU shape-energy model if missing, then runs PTEA TTA
# in the standardized TU-consolidated-table config: LN+GN affine, tta_lr 1e-5, 5 steps, episodic.
# usage: bash script/run_pttea_tu_track.sh <src>
SRC=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-6000}
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; echo "[guard] free=${free}MB < ${THRESH}MB, wait..."; sleep 30; done; }

# --- per-source phase-1 TU checkpoint, target, eval flags, exp dir ---
case "$SRC" in
  isic)     P1=history/transunet_isic_stage1/last_epoch_101.pth;     TGT=ph2;         EVAL=""; EXP="TU_CMP/pttea_isic_to_ph2";;
  tn3k)     P1=history/transunet_tn3k_stage1/last_epoch_101.pth;     TGT=ddti;        EVAL=""; EXP="TU_CMP/pttea_tn3k_to_ddti";;
  shenzhen) P1=history/transunet_shenzhen_stage1/last_epoch_100.pth; TGT=montgomery;  EVAL=""; EXP="TU_CMP/pttea_shenzhen_to_montgomery";;
  crag)     P1=history/transunet_crag_stage1/last_epoch_101.pth;     TGT=glas;        EVAL=""; EXP="TU_CMP/pttea_crag_to_glas";;
  lits)     P1=history/transunet_lits_stage1_gray/last_epoch_50.pth; TGT=3d-ircadb;   EVAL="--eval_3d --ircad_liver_only"; EXP="3D/lits_t_pttea";;
  *) echo "unknown src $SRC"; exit 1;;
esac
E=history/UNET/energy_tu_$SRC/energy_last.pth

# --- 1. train TU energy model if missing (arch transunet, 50ep bs8, matches energy_tu_mmwhs_mr) ---
if [ ! -f "$E" ]; then
  guard; echo "###### PTEA-TU ENERGY-TRAIN $SRC ###### $(date)"
  python train_energy_unet.py --data "$SRC" --stage1_pth "$P1" --tag energy_tu --arch transunet \
    --epoch 50 --batch_size 8 --num_workers 8 || { echo "[$SRC energy] FAILED"; exit 1; }
fi
[ -f "$E" ] || { echo "[$SRC] energy ckpt missing -> abort"; exit 1; }

# --- 2. PTEA TTA (standardized TU config) ---
guard; echo "###### PTEA-TU TTA $SRC->$TGT ###### $(date)"
python adapt/test_tta.py --exp_name "$EXP" --adapter pttea_phase1 --arch transunet \
  --pretrain "$P1" --data "$TGT" $EVAL \
  --pttea_energy_dir "$E" --pttea_patch_size 14 \
  --trainable_affine_layers ln gn --tta_lr 1e-5 --tta_steps 5 --no_visualize || echo "[pttea-tu $SRC->$TGT] FAILED"
echo "###### PTEA-TU_DONE $SRC $TGT ###### $(date)"
