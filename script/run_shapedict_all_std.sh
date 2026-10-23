#!/bin/bash
# Shape-Dictionary SDG-TTA (Liu et al., AAAI 2023) over ALL 4 UNet pairs, STANDARDIZED config
# (BN affine, lr 1e-5, 5 steps, episodic) to match the tent/sar/cotta/... baseline column.
# Per pair: learn dictionary + train ShapeDictUNet (if missing) -> dual-consistency TTA.
# usage: bash script/run_shapedict_all_std.sh
# Train  -> history/UNET/shapedict_<src>/{dictionary.npy, shapedict_last_50.pth}
# TTA    -> history/UNET/shapedict_std_<src>_to_<tgt>/
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-3500}
guard(){ echo "[guard] $(date) waiting >= ${THRESH}MB free for $1 ...";
  while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' ');
    [ "${free:-0}" -ge "$THRESH" ]&&{ echo "[guard] ${free}MB free -> $1 $(date)"; break; }; sleep 30; done; }

for pair in "isic:ph2" "tn3k:ddti" "shenzhen:montgomery" "crag:glas"; do
  SRC=${pair%%:*}; TGT=${pair##*:}
  P1=history/UNET/$SRC/last_epoch_80.pth
  CKPT=history/UNET/shapedict_$SRC/shapedict_last_50.pth
  if [ ! -f "$P1" ]; then echo "[$SRC->$TGT] missing phase-1 $P1 -> skip"; continue; fi

  if [ ! -f "$CKPT" ]; then
    guard "shapedict-train $SRC"
    echo "########## SHAPEDICT TRAIN $SRC ########## $(date)"
    python train_shapedict_unet.py --data "$SRC" --stage1_pth "$P1" --epoch 50 \
      --K 48 --dict_res 96 --max_masks 1500 --batch_size 8 --num_workers 8 \
      || { echo "[$SRC shapedict-train] FAILED"; continue; }
  fi
  [ -f "$CKPT" ] || { echo "[$SRC] ckpt missing after train -> skip TTA"; continue; }

  guard "shapedict-std TTA $SRC->$TGT"
  echo "########## SHAPEDICT STD-TTA $SRC -> $TGT ########## $(date)"
  python adapt/test_tta.py --exp_name "UNET/shapedict_std_${SRC}_to_${TGT}" \
    --adapter shape_dict_phase1 --arch unet --pretrain "$CKPT" --data "$TGT" \
    --trainable_affine_layers bn --tta_lr 1e-5 --tta_steps 5 \
    --no-shapedict_online --shapedict_noise 0.1 --no_visualize \
    || echo "[shapedict-std $SRC->$TGT] FAILED"
  echo "########## SHAPEDICT_DONE $SRC $TGT ########## $(date)"
done
echo "########## ALL_SHAPEDICT_STD_DONE ########## $(date)"
