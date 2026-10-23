#!/bin/bash
# Train the missing crag prepTransUNet (warm-start from phase-1, 50 ep), then run the
# crag->glas prep-dependent comparison runs (prep-noadapt + gated-GDA). TransUNet config.
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
P1=history/transunet_crag_stage1/last_epoch_101.pth
PREP=history/prep_crag_p1init/prep_last_50.pth
COMMON="--arch transunet --trainable_affine_layers ln gn --tta_lr 1e-5 --no_visualize --data glas"
guard() { local t=$1; echo "[guard] $(date) wait >=${t}MB ..."; while true; do
  free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' ')
  [ "${free:-0}" -ge "$t" ] && { echo "[guard] ${free}MB free"; break; }; sleep 30; done; }

if [ ! -f "$PREP" ]; then
  guard 7000
  echo "########## TRAIN crag prepTransUNet (50 ep, warm-start $P1) ########## $(date)"
  python train_prep.py --exp_name prep_crag_p1init --data crag --target_data glas \
      --stage1_pth "$P1" --epoch 50 || { echo "[crag prep] TRAIN FAILED"; exit 1; }
fi
if [ ! -f "$PREP" ]; then echo "[crag prep] ckpt still missing -> abort prep-dependent runs"; exit 1; fi

guard 4000
echo "########## TU tu_prepnoadapt_crag_to_glas ########## $(date)"
python adapt/test_tta.py --exp_name TU_CMP/tu_prepnoadapt_crag_to_glas \
    --adapter gated_global_descriptor_adaptor --pretrain "$PREP" --ggda_mode source_only --tta_steps 5 $COMMON \
    || echo "[tu_prepnoadapt_crag_to_glas] FAILED"
guard 4000
echo "########## TU tu_gatedgda_crag_to_glas ########## $(date)"
python adapt/test_tta.py --exp_name TU_CMP/tu_gatedgda_crag_to_glas \
    --adapter gated_global_descriptor_adaptor --pretrain "$PREP" --ggda_mode full --tta_steps 5 \
    --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 --gda_lambda_view 1 --gda_lambda_anchor 0 \
    --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 $COMMON || echo "[tu_gatedgda_crag_to_glas] FAILED"
echo "########## TU_CRAG_PREP_DONE ########## $(date)"
