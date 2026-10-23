#!/bin/bash
# Shape-Dictionary SDG-TTA (Liu et al., AAAI 2023) track for ONE src->tgt:
# learn the shape dictionary + train ShapeDictUNet (if missing), then run dual-consistency
# TTA in BOTH the paper-native config and the standardized-suite config.
# usage: bash script/run_shapedict_unet_track.sh <src> <tgt>
SRC=$1; TGT=$2
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-4000}
P1=history/UNET/$SRC/last_epoch_80.pth
DIR=history/UNET/shapedict_$SRC
CKPT=$DIR/shapedict_last_50.pth
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; sleep 30; done; }

if [ ! -f "$CKPT" ]; then
  guard; echo "###### SHAPEDICT TRAIN $SRC ###### $(date)"
  python train_shapedict_unet.py --data "$SRC" --stage1_pth "$P1" --epoch 50 \
    --K 48 --dict_res 96 --max_masks 1500 --batch_size 16 --num_workers 8 || { echo "[$SRC shapedict-train] FAILED"; exit 1; }
fi
[ -f "$CKPT" ] || { echo "[$SRC] shapedict ckpt missing -> abort"; exit 1; }

# paper-native: online/continual, 1 step, lr 1e-3, BN affine, noise 0.1 + dropout
guard; echo "###### SHAPEDICT TTA (native) $SRC->$TGT ###### $(date)"
python adapt/test_tta.py --exp_name "UNET/shapedict_native_${SRC}_to_${TGT}" --adapter shape_dict_phase1 --arch unet \
  --pretrain "$CKPT" --data "$TGT" --trainable_affine_layers bn \
  --tta_lr 1e-3 --tta_steps 1 --shapedict_online --shapedict_noise 0.1 --no_visualize || echo "[shapedict-native $SRC->$TGT] FAILED"

# standardized-suite: episodic, 5 steps, lr 1e-5 (apples-to-apples with tent/sar/cotta)
guard; echo "###### SHAPEDICT TTA (std) $SRC->$TGT ###### $(date)"
python adapt/test_tta.py --exp_name "UNET/shapedict_std_${SRC}_to_${TGT}" --adapter shape_dict_phase1 --arch unet \
  --pretrain "$CKPT" --data "$TGT" --trainable_affine_layers bn \
  --tta_lr 1e-5 --tta_steps 5 --no-shapedict_online --shapedict_noise 0.1 --no_visualize || echo "[shapedict-std $SRC->$TGT] FAILED"

echo "###### SHAPEDICT_DONE $SRC $TGT ###### $(date)"
