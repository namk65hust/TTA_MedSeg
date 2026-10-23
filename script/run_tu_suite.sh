#!/bin/bash
# TransUNet TTA COMPARISON suite for ONE src->tgt pair (mirrors the UNet comparison).
# Config: --arch transunet, LN+GN affine, tta_lr 1e-5, episodic. Saves to
# history/TU_CMP/tu_<method>_<src>_to_<tgt>/. Prep-dependent runs (prep-noadapt via
# gated-GDA source_only, and gated-GDA full) are skipped if the prep ckpt is absent.
# usage: bash script/run_tu_suite.sh <src> <tgt>
SRC=$1; TGT=$2
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh
conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-4000}
P1=$(ls history/transunet_${SRC}_stage1/last_epoch_*.pth 2>/dev/null | head -1)
PREP=history/prep_${SRC}_p1init/prep_last_50.pth
DEY=history/deynet_${SRC}/deynet_last_40.pth
COMMON="--arch transunet --trainable_affine_layers ln gn --tta_lr 1e-5 --no_visualize --data $TGT"

guard() { echo "[guard] $(date) wait >=${THRESH}MB ..."; while true; do
  free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' ')
  [ "${free:-0}" -ge "$THRESH" ] && { echo "[guard] ${free}MB free"; break; }; sleep 30; done; }
run() { local exp=$1; shift; guard; echo "########## TU $exp ########## $(date)"
  python adapt/test_tta.py --exp_name "TU_CMP/$exp" $COMMON "$@" || echo "[$exp] FAILED"
  echo "########## TU_DONE $exp ########## $(date)"; }

# --- new/arch-risky combos FIRST so any TransUNet-specific bug surfaces early ---
run "tu_noadapt_${SRC}_to_${TGT}"     --adapter noadapt_phase1 --pretrain "$P1"
if [ -f "$PREP" ]; then
  run "tu_gatedgda_${SRC}_to_${TGT}"    --adapter gated_global_descriptor_adaptor --pretrain "$PREP" --ggda_mode full --tta_steps 5 \
        --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 --gda_lambda_view 1 --gda_lambda_anchor 0 --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1
  run "tu_prepnoadapt_${SRC}_to_${TGT}" --adapter gated_global_descriptor_adaptor --pretrain "$PREP" --ggda_mode source_only --tta_steps 5
else
  echo "[!] $PREP missing -> prep-noadapt + gated-GDA for $SRC deferred (train crag prep first)"
fi
run "tu_grata_${SRC}_to_${TGT}" --adapter grata_phase1       --pretrain "$P1" --tta_steps 1
run "tu_detta_${SRC}_to_${TGT}" --adapter detta_phase1       --pretrain "$DEY" --tta_steps 5

# --- proven-pattern phase-1 baselines ---
run "tu_tent_${SRC}_to_${TGT}"  --adapter tent_phase1        --pretrain "$P1" --tta_steps 5
run "tu_sar_${SRC}_to_${TGT}"   --adapter sar_phase1         --pretrain "$P1" --tta_steps 5
run "tu_eata_${SRC}_to_${TGT}"  --adapter eata_phase1        --pretrain "$P1" --tta_steps 5
run "tu_cotta_${SRC}_to_${TGT}" --adapter cotta_phase1       --pretrain "$P1" --tta_steps 5
run "tu_shape_${SRC}_to_${TGT}" --adapter shape_moment_phase1 --pretrain "$P1" --tta_steps 5
echo "########## TU_SUITE_DONE $SRC $TGT ########## $(date)"
