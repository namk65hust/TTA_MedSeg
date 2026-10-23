#!/bin/bash
# PTEA TTA (energy model already trained) at given lr/steps. args: <src> <tgt> <lr> <steps> <tag>
SRC=$1; TGT=$2; LR=$3; STEPS=$4; TAG=$5
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-3500}
E=history/UNET/energy_$SRC/energy_last.pth; P1=history/UNET/$SRC/last_epoch_80.pth
while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; sleep 20; done
echo "###### PTEA $TAG $SRC->$TGT (lr=$LR steps=$STEPS) ###### $(date)"
python adapt/test_tta.py --exp_name "UNET/${TAG}_${SRC}_to_${TGT}" --adapter pttea_phase1 --arch unet \
  --pretrain "$P1" --data "$TGT" --pttea_energy_dir "$E" --pttea_patch_size 14 \
  --trainable_affine_layers bn --tta_lr "$LR" --tta_steps "$STEPS" --no_visualize || echo "[$TAG $SRC->$TGT] FAILED"
echo "###### PTEA_DONE $TAG $SRC $TGT ###### $(date)"
