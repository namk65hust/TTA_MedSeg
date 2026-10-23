#!/bin/bash
# Re-run the full UNet TTA table at lr 5e-3, tta_steps 1 (batch-stat) for ONE src->tgt pair.
# 8 methods: tent, sar, eata, cotta, shape, grata (phase-1 UNet); detta (DeY-UNet); gated-GDA (prep-UNet).
# usage: bash script/run_lr5e3_suite.sh <src> <tgt>   -> history/UNET/lr5e3_<method>_<src>_to_<tgt>/
SRC=$1; TGT=$2
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-3500}
P1=history/UNET/$SRC/last_epoch_80.pth
DEY=history/UNET/deynet_$SRC/deynet_last_40.pth
PREP=history/UNET/prep_$SRC/prep_last_50.pth
COMMON="--arch unet --trainable_affine_layers bn --tta_lr 5e-3 --tta_steps 1 --no_visualize --data $TGT"
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; sleep 30; done; }
run(){ local exp=$1; shift; guard; echo "###### LR5E3 $exp ###### $(date)"; python adapt/test_tta.py --exp_name "UNET/lr5e3_$exp" $COMMON "$@" || echo "[$exp] FAILED"; }
run "tent_${SRC}_to_${TGT}"     --adapter tent_phase1         --pretrain "$P1"
run "sar_${SRC}_to_${TGT}"      --adapter sar_phase1          --pretrain "$P1"
run "eata_${SRC}_to_${TGT}"     --adapter eata_phase1         --pretrain "$P1"
run "cotta_${SRC}_to_${TGT}"    --adapter cotta_phase1        --pretrain "$P1"
run "shape_${SRC}_to_${TGT}"    --adapter shape_moment_phase1 --pretrain "$P1"
run "grata_${SRC}_to_${TGT}"    --adapter grata_phase1        --pretrain "$P1"
run "detta_${SRC}_to_${TGT}"    --adapter detta_phase1        --pretrain "$DEY"
run "gatedgda_${SRC}_to_${TGT}" --adapter gated_global_descriptor_adaptor --pretrain "$PREP" \
     --ggda_mode full --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 --gda_lambda_view 1 --gda_lambda_anchor 0 --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1
echo "###### LR5E3_SUITE_DONE $SRC $TGT ###### $(date)"
