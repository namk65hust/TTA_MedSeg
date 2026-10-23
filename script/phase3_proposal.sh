# Tent + proposal losses.
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
    --exp_name exp_transunet_phase3_proposal \
    --pretrain /mnt/disk1/namnp/Exp-TransUNet/history/6_18/tu_phase2_fgratio_blindCLS/last_epoch_20.pth \
    --data ph2 \
    --ph2_test \
    --adapter tent \
    --cls_label_source heuristic \
    --cls_heuristic fg_ratio \
    --cls_heuristic_threshold 0.5 \
    --lambda_att 1 \
    --lambda_corr 10 \
    --lambda_dual 0 \
    --tta_steps 5 \
    --trainable_affine_layers ln gn

# EATA + proposal losses.
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
    --exp_name exp_transunet_phase3_proposal \
    --pretrain /mnt/disk1/namnp/Exp-TransUNet/history/6_18/tu_phase2_fgratio_blindCLS/last_epoch_20.pth \
    --data ph2 \
    --ph2_test \
    --adapter eata \
    --cls_label_source heuristic \
    --cls_heuristic fg_ratio \
    --cls_heuristic_threshold 0.5 \
    --lambda_att 1 \
    --lambda_corr 10 \
    --lambda_dual 0 \
    --tta_steps 5 \
    --trainable_affine_layers ln gn \
    --eata_e_margin 0.5 \
    --eata_d_margin 0.05

# SAR + proposal losses. SAR reset-by-EMA disabled.
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
    --exp_name exp_transunet_phase3_proposal \
    --pretrain /mnt/disk1/namnp/Exp-TransUNet/history/6_18/tu_phase2_fgratio_blindCLS/last_epoch_20.pth \
    --data ph2 \
    --ph2_test \
    --adapter sar \
    --cls_label_source heuristic \
    --cls_heuristic fg_ratio \
    --cls_heuristic_threshold 0.5 \
    --lambda_att 1 \
    --lambda_corr 10 \
    --lambda_dual 0 \
    --tta_steps 5 \
    --trainable_affine_layers ln gn \
    --sar_e_margin 0.5

# CoTTA + proposal losses.
CUDA_VISIBLE_DEVICES=0 python adapt/test_tta.py \
    --exp_name exp_transunet_phase3_proposal \
    --pretrain /mnt/disk1/namnp/Exp-TransUNet/history/6_18/tu_phase2_fgratio_blindCLS/last_epoch_20.pth \
    --data ph2 \
    --ph2_test \
    --adapter cotta \
    --cls_label_source heuristic \
    --cls_heuristic fg_ratio \
    --cls_heuristic_threshold 0.5 \
    --lambda_att 1 \
    --lambda_corr 10 \
    --lambda_dual 0 \
    --tta_steps 5 \
    --trainable_affine_layers ln gn \
    --cotta_ap 0.7 \
    --cotta_num_aug 4 \
    --cotta_optimizer Adam
