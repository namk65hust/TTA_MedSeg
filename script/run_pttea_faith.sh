#!/bin/bash
# Faithful PTEA: train energy model (Dice-only FGSM + full spatial aug) -> energyf_<src>, then PTEA TTA lr1e-5/s5.
SRC=$1; TGT=$2
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-4000}
P1=history/UNET/$SRC/last_epoch_80.pth; EF=history/UNET/energyf_$SRC/energy_last.pth
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; sleep 20; done; }
if [ ! -f "$EF" ]; then
  guard; echo "###### FAITH ENERGY-TRAIN $SRC ###### $(date)"
  python train_energy_unet.py --data "$SRC" --stage1_pth "$P1" --tag energyf --epoch 100 --batch_size 16 --num_workers 8 || { echo "[$SRC energyf] FAILED"; exit 1; }
fi
[ -f "$EF" ] || { echo "[$SRC] energyf missing"; exit 1; }
guard; echo "###### FAITH PTEA $SRC->$TGT (lr1e-5 s5) ###### $(date)"
python adapt/test_tta.py --exp_name "UNET/pttea_faith_${SRC}_to_${TGT}" --adapter pttea_phase1 --arch unet \
  --pretrain "$P1" --data "$TGT" --pttea_energy_dir "$EF" --pttea_patch_size 14 \
  --trainable_affine_layers bn --tta_lr 1e-5 --tta_steps 5 --no_visualize || echo "[pttea_faith $SRC->$TGT] FAILED"
echo "###### FAITH_DONE $SRC $TGT ###### $(date)"
