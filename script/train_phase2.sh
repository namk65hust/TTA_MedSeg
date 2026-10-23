CUDA_VISIBLE_DEVICES=0 python train_transunet_phase2.py \
  --exp_name tu_phase2_fgratio_blindCLS \
  --data isic \
  --stage1_pth /mnt/disk1/namnp/Exp-TransUNet/history/transunet_isic_stage1/last_epoch_101.pth \
  --save_interval 1 \
  --cls_label_source heuristic \
  --cls_heuristic fg_ratio \
  --cls_heuristic_threshold 0.5 \
  --train_mode_params full \
  --cls_attention_mode cls_reads_patches \
  --epoch 20

CUDA_VISIBLE_DEVICES=0 python train_transunet_phase2.py \
  --exp_name tu_isic_phase2_fgratio_seeCLS_lr1e5 \
  --data isic \
  --stage1_pth /mnt/disk1/namnp/Exp-TransUNet/history/transunet_isic_stage1/last_epoch_101.pth \
  --save_interval 1 \
  --cls_label_source heuristic \
  --cls_heuristic fg_ratio \
  --cls_heuristic_threshold 0.5 \
  --train_mode_params full \
  --cls_attention_mode full \
  --epoch 20

# train phase 2 on TN3K: blind CLS.
CUDA_VISIBLE_DEVICES=0 python train_transunet_phase2.py \
  --exp_name tu_tn3k_phase2_fgratio_blindCLS_lr1e5_clsw0p5 \
  --data tn3k \
  --tn3k_root /mnt/disk1/namnp/GSTransUNet/Ultrasound/TN3K/tn3k \
  --stage1_pth /mnt/disk1/namnp/Exp-TransUNet/history/transunet_tn3k_stage1/last_epoch_101.pth \
  --save_interval 2 \
  --cls_label_source heuristic \
  --cls_heuristic fg_ratio \
  --cls_heuristic_threshold 0.5 \
  --cls_weight 0.5 \
  --train_mode_params full \
  --cls_attention_mode cls_reads_patches \
  --base_lr 1e-5 \
  --epoch 20

# train phase 2 on TN3K: see CLS.
CUDA_VISIBLE_DEVICES=0 python train_transunet_phase2.py \
  --exp_name tu_tn3k_phase2_fgratio_seeCLS_lr1e5_clsw0p5 \
  --data tn3k \
  --tn3k_root /mnt/disk1/namnp/GSTransUNet/Ultrasound/TN3K/tn3k \
  --stage1_pth /mnt/disk1/namnp/Exp-TransUNet/history/transunet_tn3k_stage1/last_epoch_101.pth \
  --save_interval 2 \
  --cls_label_source heuristic \
  --cls_heuristic fg_ratio \
  --cls_heuristic_threshold 0.5 \
  --cls_weight 0.5 \
  --train_mode_params full \
  --cls_attention_mode full \
  --base_lr 1e-5 \
  --epoch 20
