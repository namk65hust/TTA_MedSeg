#!/bin/bash
# Sweep --ggda_gate_skip_thresh in {0.1,0.3,0.5,0.7,0.9} for the gated_global adapter
# on TN3K->DDTI at tta_lr 1e-5. Higher skip_thresh => adapt only the most-reliable
# samples (skip the rest) => closer to prep no-adapt (0.7398). GPU-gated.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
GPU_THRESH=${GPU_THRESH:-11000}
PREP=history/prep_tn3k_p1init/prep_last_50.pth
LR=1e-5
[ -f "$PREP" ] || { echo "missing prep ckpt $PREP"; exit 1; }

for S in 0.1 0.3 0.5 0.7 0.9; do
  echo "[guard] $(date) waiting for >= ${GPU_THRESH}MB free GPU before skip=$S ..."
  while true; do
    free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$GPU_THRESH" ]; then echo "[guard] ${free}MB free -> skip=$S $(date)"; break; fi
    sleep 60
  done
  NAME=exp_tn3k_ggda_gated_lr1e5_skip${S//./p}
  echo "########## GGDA gated_global lr=$LR skip_thresh=$S on ddti ########## $(date)"
  python adapt/test_tta.py --exp_name "$NAME" --adapter gated_global_descriptor_adaptor \
      --pretrain "$PREP" --data ddti --ggda_mode gated_global \
      --tta_lr $LR --tta_steps 5 --trainable_affine_layers ln gn \
      --gda_lambda_global 1.0 --ggda_num_aug 4 --ggda_gate_skip_thresh "$S" --no_visualize \
      || echo "[skip=$S] FAILED"
  echo "########## GGDA_SKIP_DONE skip=$S ########## $(date)"
done
echo "########## ALL_GGDA_SKIP_DONE ########## $(date)"
