# train on isic
cd /mnt/disk1/namnp/Exp-TransUNet
CUDA_VISIBLE_DEVICES=0 python train_transunet.py --exp_name transunet_isic_stage1

# test on ph2
CUDA_VISIBLE_DEVICES=0 python test_transunet.py --checkpoint /mnt/disk1/namnp/Exp-TransUNet/history/transunet_isic_stage1/last_epoch_101.pth

# train phase 1 on TN3K
cd /mnt/disk1/namnp/Exp-TransUNet
CUDA_VISIBLE_DEVICES=0 python train_transunet.py \
    --exp_name transunet_tn3k_stage1 \
    --data tn3k \
    --tn3k_root /mnt/disk1/namnp/GSTransUNet/Ultrasound/TN3K/tn3k

# test on ddti
CUDA_VISIBLE_DEVICES=0 python test_transunet.py \
    --checkpoint /mnt/disk1/namnp/Exp-TransUNet/history/transunet_tn3k_stage1/last_epoch_101.pth \
    --data ddti \
    --output_dir ./history/ddti_transunet_eval