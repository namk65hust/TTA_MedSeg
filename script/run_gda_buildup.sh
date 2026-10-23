#!/bin/bash
# gated-GDA component BUILD-UP ablation on TransUNet, forward CT-modality tracks (mmwhs=MRI->CT, lits=LiTS->IRCADb), 3D.
# Clean nested build-up (anchor ON, view OFF); each config adds one component to the prep model.
# usage: bash script/run_gda_buildup.sh <mmwhs|lits> <ent_anchor|ent_anchor_sdm|prop_wo_sdf|proposal>
TRACK=$1; CFG=$2
cd /mnt/disk1/namnp/Exp-TransUNet
source /mnt/disk1/miniconda3/etc/profile.d/conda.sh; conda activate gs-transunet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
THRESH=${THRESH:-6000}
guard(){ while true; do free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits|head -1|tr -d ' '); [ "${free:-0}" -ge "$THRESH" ]&&break; echo "[guard] free=${free}MB<${THRESH}, wait"; sleep 30; done; }

case "$TRACK" in
  mmwhs) PREP=history/prep_mmwhs_mr_p1init/prep_last_50.pth; TGT=mmwhs_ct3d; EVAL="--eval_3d";;
  lits)  PREP=history/prep_lits_p1init/prep_last_25.pth;     TGT=3d-ircadb; EVAL="--eval_3d --no-ircad_liver_only";;
  *) echo "unknown track $TRACK"; exit 1;;
esac
# build-up components: entropy + anchor always on; view off. Add global (uniform->gated) then sdf.
LE=1; LA=1; LV=0; LG=0; LC=0; NOGATE=""
case "$CFG" in
  ent_anchor)      LG=0; LC=0;;                      # entropy + anchor
  ent_anchor_sdm)  LG=1; LC=0; NOGATE="--ggda_no_gate";;  # + global descriptor, uniform ("same") weights
  prop_wo_sdf)     LG=1; LC=0;;                      # + reliability gate (gated global), no sdf
  proposal)        LG=1; LC=1;;                      # + sdf consistency (full build-up)
  *) echo "unknown cfg $CFG"; exit 1;;
esac
EXP=history/3D/${TRACK}_t_bldabl_${CFG}
if grep -qE "3D Dice \(mean" "$EXP/tta_test_log.txt" 2>/dev/null; then
  echo "### BLD_SKIP $TRACK $CFG (has result)"; echo "### BLD_DONE $TRACK $CFG skip"; exit 0; fi

guard; echo "### BLD $TRACK $CFG $(date)"
python adapt/test_tta.py --exp_name "3D/${TRACK}_t_bldabl_${CFG}" --adapter gated_global_descriptor_adaptor --arch transunet \
  --trainable_affine_layers ln gn --tta_lr 1e-5 --tta_steps 5 --output_class 2 \
  --pretrain "$PREP" --data "$TGT" $EVAL --ggda_mode full \
  --gda_lambda_ent $LE --gda_lambda_anchor $LA --gda_lambda_view $LV --gda_lambda_global $LG --gda_lambda_corr $LC \
  --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 $NOGATE --no_visualize || echo "[bld $TRACK $CFG] FAILED"
echo "### BLD_DONE $TRACK $CFG $(date)"
