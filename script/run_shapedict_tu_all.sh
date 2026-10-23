#!/bin/bash
# Shape-Dictionary SDG-TTA (Liu et al., AAAI 2023) on the TransUNet track, ALL 4 pairs,
# standardized config (LN+GN affine, lr 1e-5, 5 steps, episodic) to match the TU baseline table.
# Per pair: learn dictionary + train ShapeDictTransUNet (warm-start phase-1 TU) -> dual-consistency TTA.
# usage: bash script/run_shapedict_tu_all.sh
# Train -> history/shapedict_tu_<src>/{dictionary.npy, shapedict_last_50.pth}
# TTA   -> history/TU_CMP/shapedict_<src>_to_<tgt>/
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
THRESH=${THRESH:-6000}
guard(){ echo "[guard] $(date) waiting >= ${THRESH}MB free for $1 ...";
  while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' ');
    [ "${free:-0}" -ge "$THRESH" ]&&{ echo "[guard] ${free}MB free -> $1 $(date)"; break; }; sleep 30; done; }

for pair in "isic:ph2" "tn3k:ddti" "shenzhen:montgomery" "crag:glas"; do
  SRC=${pair%%:*}; TGT=${pair##*:}
  P1=$(ls history/transunet_${SRC}_stage1/last_epoch_*.pth 2>/dev/null | head -1)
  CKPT=history/shapedict_tu_$SRC/shapedict_last_50.pth
  if [ -z "$P1" ] || [ ! -f "$P1" ]; then echo "[$SRC->$TGT] missing phase-1 TU ckpt -> skip"; continue; fi

  if [ ! -f "$CKPT" ]; then
    guard "shapedict-tu-train $SRC"
    echo "########## SHAPEDICT-TU TRAIN $SRC ########## $(date)"
    python train_shapedict_transunet.py --data "$SRC" --stage1_pth "$P1" --epoch 50 \
      --K 48 --dict_res 96 --max_masks 1500 --batch_size 4 --num_workers 8 \
      --base_lr 1e-4 --grad_clip 10 || { echo "[$SRC shapedict-tu-train] FAILED"; continue; }
  fi
  [ -f "$CKPT" ] || { echo "[$SRC] ckpt missing after train -> skip TTA"; continue; }

  guard "shapedict-tu TTA $SRC->$TGT"
  echo "########## SHAPEDICT-TU STD-TTA $SRC -> $TGT ########## $(date)"
  python adapt/test_tta.py --exp_name "TU_CMP/shapedict_${SRC}_to_${TGT}" \
    --adapter shape_dict_phase1 --arch transunet --pretrain "$CKPT" --data "$TGT" \
    --trainable_affine_layers ln gn --tta_lr 1e-5 --tta_steps 5 \
    --no-shapedict_online --shapedict_noise 0.1 --no_visualize \
    || echo "[shapedict-tu $SRC->$TGT] FAILED"
  echo "########## SHAPEDICT-TU_DONE $SRC $TGT ########## $(date)"
done
echo "########## ALL_SHAPEDICT_TU_DONE ########## $(date)"
