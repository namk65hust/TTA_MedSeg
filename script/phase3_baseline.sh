# Phase-1 TransUNet baseline inference.
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
    --exp_name exp_transunet_phase3_baseline \
    --adapter noadapt_phase1 \
    --checkpoint /mnt/disk1/namnp/Exp-TransUNet/history/transunet_isic_stage1/last_epoch_101.pth \
    --data ph2 \
    --ph2_test

# Phase-2 MT-like TransUNet baseline inference.
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
    --exp_name exp_transunet_phase3_baseline \
    --adapter noadapt_phase2 \
    --pretrain /mnt/disk1/namnp/Exp-TransUNet/history/6_18/tu_phase2_fgratio_blindCLS/last_epoch_20.pth \
    --data ph2 \
    --ph2_test \
    --cls_label_source heuristic \
    --cls_heuristic fg_ratio \
    --cls_heuristic_threshold 0.5

# Tent baseline: mask/class entropy only.
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
    --exp_name exp_transunet_phase3_baseline \
    --pretrain /mnt/disk1/namnp/Exp-TransUNet/history/6_18/tu_phase2_fgratio_blindCLS/last_epoch_20.pth \
    --data ph2 \
    --ph2_test \
    --adapter tent \
    --cls_label_source heuristic \
    --cls_heuristic fg_ratio \
    --cls_heuristic_threshold 0.5 \
    --lambda_att 0 \
    --lambda_corr 0 \
    --lambda_dual 0 \
    --tta_steps 5 \
    --trainable_affine_layers ln gn

# EATA baseline: EATA filtering/regularization with mask/class entropy only.
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
    --exp_name exp_transunet_phase3_baseline \
    --pretrain /mnt/disk1/namnp/Exp-TransUNet/history/6_18/tu_phase2_fgratio_blindCLS/last_epoch_20.pth \
    --data ph2 \
    --ph2_test \
    --adapter eata \
    --cls_label_source heuristic \
    --cls_heuristic fg_ratio \
    --cls_heuristic_threshold 0.5 \
    --lambda_att 0 \
    --lambda_corr 0 \
    --lambda_dual 0 \
    --tta_steps 5 \
    --trainable_affine_layers ln gn \
    --eata_e_margin 0.5 \
    --eata_d_margin 0.05

# SAR baseline: SAR reliable entropy + SAM, reset-by-EMA disabled.
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
    --exp_name exp_transunet_phase3_baseline \
    --pretrain /mnt/disk1/namnp/Exp-TransUNet/history/6_18/tu_phase2_fgratio_blindCLS/last_epoch_20.pth \
    --data ph2 \
    --ph2_test \
    --adapter sar \
    --cls_label_source heuristic \
    --cls_heuristic fg_ratio \
    --cls_heuristic_threshold 0.5 \
    --lambda_att 0 \
    --lambda_corr 0 \
    --lambda_dual 0 \
    --tta_steps 5 \
    --trainable_affine_layers ln gn \
    --sar_e_margin 0.5

# CoTTA baseline: teacher-student consistency only.
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
    --exp_name exp_transunet_phase3_baseline \
    --pretrain /mnt/disk1/namnp/Exp-TransUNet/history/6_18/tu_phase2_fgratio_blindCLS/last_epoch_20.pth \
    --data ph2 \
    --ph2_test \
    --adapter cotta \
    --cls_label_source heuristic \
    --cls_heuristic fg_ratio \
    --cls_heuristic_threshold 0.5 \
    --lambda_att 0 \
    --lambda_corr 0 \
    --lambda_dual 0 \
    --tta_steps 5 \
    --trainable_affine_layers ln gn \
    --cotta_ap 0.7 \
    --cotta_num_aug 4 \
    --cotta_optimizer Adam

# Phase-2 MT-like TransUNet baseline inference on DDTI.
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
    --exp_name exp_transunet_ddti_phase3_baseline_seeCLS \
    --adapter noadapt_phase2 \
    --pretrain /mnt/disk1/namnp/Exp-TransUNet/history/6_30/tu_tn3k_phase2_fgratio_seeCLS_lr1e5_clsw0p5/last_epoch_20.pth \
    --data ddti \
    --cls_label_source heuristic \
    --cls_heuristic fg_ratio \
    --cls_heuristic_threshold 0.5

# Phase-2 MT-like TransUNet baseline inference on DDTI.
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
    --exp_name exp_transunet_ddti_phase3_baseline_blindCLS \
    --adapter noadapt_phase2 \
    --pretrain /mnt/disk1/namnp/Exp-TransUNet/history/6_30/tu_tn3k_phase2_fgratio_blindCLS_lr1e5_clsw0p5/last_epoch_20.pth \
    --data ddti \
    --cls_label_source heuristic \
    --cls_heuristic fg_ratio \
    --cls_heuristic_threshold 0.5