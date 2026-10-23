#!/bin/bash
# PTEA track for ONE src->tgt: train the shape-energy model (if missing) then run PTEA TTA.
# usage: bash script/run_pttea_track.sh <src> <tgt>
SRC=$1; TGT=$2
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-4000}
P1=history/UNET/$SRC/last_epoch_80.pth
E=history/UNET/energy_$SRC/energy_last.pth
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; sleep 30; done; }
if [ ! -f "$E" ]; then
  guard; echo "###### PTEA ENERGY-TRAIN $SRC ###### $(date)"
  python train_energy_unet.py --data "$SRC" --stage1_pth "$P1" --epoch 100 --batch_size 16 --num_workers 8 || { echo "[$SRC energy] FAILED"; exit 1; }
fi
[ -f "$E" ] || { echo "[$SRC] energy ckpt missing -> abort"; exit 1; }
guard; echo "###### PTEA TTA $SRC->$TGT ###### $(date)"
python adapt/test_tta.py --exp_name "UNET/pttea_${SRC}_to_${TGT}" --adapter pttea_phase1 --arch unet \
  --pretrain "$P1" --data "$TGT" --pttea_energy_dir "$E" --pttea_patch_size 14 \
  --trainable_affine_layers bn --tta_lr 1e-2 --tta_steps 10 --no_visualize || echo "[pttea $SRC->$TGT] FAILED"
echo "###### PTEA_DONE $SRC $TGT ###### $(date)"
