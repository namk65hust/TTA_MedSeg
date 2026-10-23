#!/bin/bash
# Adaptation-utility runs for LiTS->IRCADb on UNet. Per-volume 3D Dice under:
#   base            : gated-GDA adaptation with SDM/global OFF (ent+corr+view only)
#   <descriptor>    : base + ONLY that descriptor's global term, UNGATED (uniform weight)
# All use --ggda_no_gate so no reliability-based sample-skip confounds the Base; only lambda_global
# and the active descriptor differ. usage: bash script/run_util_lits_unet.sh <base|fg_ratio|centroid|moments2|boundary_area>
CFG=$1
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-5000}
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; echo "[guard] free=${free}MB<${THRESH}, wait"; sleep 30; done; }

COMMON="--adapter gated_global_descriptor_adaptor --arch unet --trainable_affine_layers bn \
  --tta_lr 1e-5 --tta_steps 5 --output_class 2 --pretrain history/UNET_PREP/lits/prep_last_25.pth \
  --data 3d-ircadb --eval_3d --no-ircad_liver_only --ggda_mode full \
  --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_view 1 --gda_lambda_anchor 0 \
  --ggda_num_aug 4 --ggda_no_gate --no_visualize"
if [ "$CFG" = "base" ]; then
  EXTRA="--gda_lambda_global 0"; EXP=3D/lits_u_util_base
else
  EXTRA="--gda_lambda_global 1 --gda_descriptors $CFG"; EXP=3D/lits_u_util_$CFG
fi
if grep -qE "3D Dice \(mean" "history/$EXP/tta_test_log.txt" 2>/dev/null; then
  echo "### UTIL_SKIP $CFG (has result)"; echo "### UTIL_DONE $CFG skip"; exit 0; fi
guard; echo "### UTIL $CFG $(date)"
python adapt/test_tta.py --exp_name "$EXP" $COMMON $EXTRA || echo "[util $CFG] FAILED"
echo "### UTIL_DONE $CFG $(date)"
