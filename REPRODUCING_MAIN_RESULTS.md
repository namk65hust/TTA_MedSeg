# Tái lập các main result

[MAIN_RESULTS.md](MAIN_RESULTS.md) là bảng số liệu chính. Manifest
[`artifacts/main_checkpoints.json`](artifacts/main_checkpoints.json) liên kết
124 main run với log, tham số đánh giá và checkpoint/energy model/dictionary.
Số liệu của 124 run đã được đối chiếu với log có trạng thái hoàn tất, không
phải chạy lại inference trong lần chuẩn bị commit này.

## Lấy checkpoint

Các file được chọn nằm ở đường dẫn `history/...` ban đầu và được quản lý bằng
Git LFS. Sau khi repo và các object LFS đã được push thành công:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/namk65hust/Exp-TransUNet.git
cd Exp-TransUNet
git lfs install --local
git lfs pull
python3 script/verify_main_checkpoints.py --sha256
```

Lệnh kiểm tra đọc khoảng 17,34 GiB, không gọi `torch.load`. Tùy chọn
`--require-exact` trả exit code 2 nếu còn thiếu đường dẫn checkpoint gốc ghi
trong log. Bộ hiện có thiếu 7 đường dẫn, liệt kê trong
[MAIN_CHECKPOINTS.md](MAIN_CHECKPOINTS.md); các bản epoch cuối hoặc đường dẫn
prep khác chưa được chứng minh tương đương với checkpoint bị thiếu.

## Môi trường và dataset

Môi trường của các thí nghiệm dùng Python 3.10, PyTorch 2.0.1/CUDA 11.8 và
torchvision 0.15.2. Các thư viện khác và quy ước code nằm trong `CLAUDE.md`.
`model/requirements.txt` là cấu hình upstream cũ, chưa phải lockfile tái lập.

Dataset không được đưa vào Git. Thư mục được trỏ bởi `GSTU_DATA_ROOT` cần giữ
cấu trúc `GSTransUNet/`, `Pathology/`, `MMWHS/` như `check_setup.py` mô tả:

```bash
export GSTU_DATA_ROOT=/path/to/dataset-root
python check_setup.py
```

Checkpoint đã huấn luyện đủ cho các lệnh đánh giá bên dưới; không bật
`--load_imagenet_pretrain`. Pretrained ImageNet gốc cần riêng khi huấn luyện
lại từ đầu và không nằm trong bộ checkpoint được chọn.

## Ví dụ main run có checkpoint hiện hữu

Chạy từ thư mục gốc repo trong môi trường thí nghiệm đã có CUDA và dataset.
Dùng tên output mới để không ghi thêm log vào kết quả đã lưu.

ResUNet ISIC→PH2, Gated-GDA với source BN statistics:

```bash
python adapt/test_tta.py \
  --exp_name reproduce/unet_isic_gatedgda \
  --arch unet --adapter gated_global_descriptor_adaptor \
  --pretrain history/UNET/prep_isic/prep_last_50.pth \
  --data ph2 --trainable_affine_layers bn --tta_lr 1e-5 --tta_steps 5 \
  --ggda_mode full --gda_keep_bn_stats \
  --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 \
  --gda_lambda_view 1 --gda_lambda_anchor 0 \
  --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 --no_visualize
```

TransUNet LiTS→IRCADb, Gated-GDA đánh giá 3D, bao gồm lát cắt rỗng:

```bash
python adapt/test_tta.py \
  --exp_name reproduce/transunet_lits_gatedgda \
  --arch transunet --adapter gated_global_descriptor_adaptor \
  --pretrain history/prep_lits_p1init/prep_last_25.pth \
  --data 3d-ircadb --eval_3d --no-ircad_liver_only \
  --trainable_affine_layers ln gn --tta_lr 1e-5 --tta_steps 5 \
  --ggda_mode full \
  --gda_lambda_ent 1 --gda_lambda_corr 1 --gda_lambda_global 1 \
  --gda_lambda_view 1 --gda_lambda_anchor 0 \
  --ggda_num_aug 4 --ggda_gate_skip_thresh 0.1 --no_visualize
```

Với PTEA, cung cấp thêm `--pttea_energy_dir` theo manifest. Với ShapeDict,
`dictionary.npy` phải nằm cạnh checkpoint; CT→MR TransUNet trong bảng chính
dùng `--shapedict_online`, còn các ShapeDict main run khác dùng
`--no-shapedict_online`. Các khác biệt này đã được lưu theo từng run.

## Giới hạn đã phát hiện khi rà soát

- Không tự thay `best_model.pth` bằng `last_epoch_*.pth`: đây là các lựa chọn
  checkpoint khác nhau. Bộ file hiện hữu chưa đủ xác nhận tái lập đủ 124 ô.
- Ba main run Gated-GDA ResUNet ghi đường dẫn `UNET_PREP/{crag,shenzhen,tn3k}`
  không còn trên máy; file ở `UNET/prep_<source>` hiện hữu nhưng chưa có bằng
  chứng hash chứng minh chúng là checkpoint gốc của các run đó.
- Một số runner lịch sử dùng `last_epoch_40.pth`, trong khi log main run
  MM-WHS dùng `best_model.pth`. Một số runner LiTS bật `--ircad_liver_only`,
  trong khi log main result 3D ghi `False`. Lấy cấu hình từ manifest/log của
  main run, không dùng mặc định của mọi runner lịch sử một cách thay thế.
- Nhiều runner vẫn ghi cứng đường dẫn máy gốc và môi trường Conda; cần sửa
  đường dẫn khi dùng trên máy khác. Mã thuật toán và số liệu cũ được giữ nguyên.
- HD95 trong báo cáo dùng pixel ở lưới 224, không phải mm. Kết quả còn phụ
  thuộc dataset split, preprocessing, seed, thư viện và môi trường GPU.
