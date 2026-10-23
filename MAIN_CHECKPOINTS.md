# Checkpoint cho main results

Bộ này được chọn theo dependency của **124 main run** trong [MAIN_RESULTS.md](MAIN_RESULTS.md),
không bao gồm toàn bộ checkpoint/sweep. Số liệu 124 run khớp log hoàn tất ở độ chính xác
hiển thị trong bảng; chưa chạy lại inference.

## Phạm vi đã kiểm tra

- **65 checkpoint `.pth` + 13 dictionary `.npy`**, tổng **17,34 GiB**, lưu bằng Git LFS.
- Mỗi file đã được tính SHA-256. Checkpoint có cấu trúc ZIP PyTorch với tensor storage;
  dictionary có header NumPy. Không nạp pickle hoặc kiểm tra model bằng GPU trong bước này.
- Manifest [artifacts/main_checkpoints.json](artifacts/main_checkpoints.json) lưu SHA-256 đầy đủ,
  kích thước, đường dẫn log, config và hai metric được đối chiếu của từng run.
- **99/124 run** có đủ file tại các đường dẫn dependency ghi trong log. **25 run** còn thiếu
  ít nhất một đường dẫn gốc. Việc khớp tên file không chứng minh nội dung checkpoint hiện tại
  giống hoàn toàn thời điểm chạy vì các log cũ không ghi hash.
- Có 74 artifact được main run tham chiếu trực tiếp còn hiện hữu; 4 checkpoint epoch cuối
  được giữ thêm như bản còn lại của các `best_model.pth` bị thiếu, chưa xác minh tương đương.

## Các đường dẫn gốc bị thiếu

Không đổi tên hay sao chép checkpoint khác để lấp các đường dẫn này. Các ứng viên dưới đây
đã nằm trong bộ Git LFS, nhưng dùng chúng có thể cho kết quả khác bảng chính.

| Đường dẫn trong log bị thiếu | Bản hiện hữu chưa xác minh tương đương | Số main run bị ảnh hưởng |
| --- | --- | ---: |
| `history/UNET/lits/best_model.pth` | `history/UNET/lits/last_epoch_30.pth` | 5 |
| `history/UNET/mmwhs_mr/best_model.pth` | `history/UNET/mmwhs_mr/last_epoch_40.pth` | 6 |
| `history/UNET_PREP/crag/prep_last_50.pth` | `history/UNET/prep_crag/prep_last_50.pth` | 1 |
| `history/UNET_PREP/shenzhen/prep_last_50.pth` | `history/UNET/prep_shenzhen/prep_last_50.pth` | 1 |
| `history/UNET_PREP/tn3k/prep_last_50.pth` | `history/UNET/prep_tn3k/prep_last_50.pth` | 1 |
| `history/transunet_mmwhs_ct_stage1/best_model.pth` | `history/transunet_mmwhs_ct_stage1/last_epoch_40.pth` | 5 |
| `history/transunet_mmwhs_mr_stage1/best_model.pth` | `history/transunet_mmwhs_mr_stage1/last_epoch_40.pth` | 6 |

Bốn `best_model.pth` bị thiếu thuộc ResUNet LiTS/MM-WHS MR và TransUNet MM-WHS MR/CT.
Các file `last_epoch_*` không được coi là best model. Ba đường dẫn `UNET_PREP` còn lại
có ứng viên cùng nguồn/tên checkpoint trong layout `UNET/prep_<source>`, nhưng thiếu
bằng chứng để xác nhận chính là file đã dùng cho main run.

## Danh sách file được commit bằng Git LFS

Vai trò được lấy từ log/adapter: `model` là trọng số mạng, `energy` là mạng năng lượng
PTEA, `dictionary` là từ điển ShapeDict. Dòng ghi “bản còn lại” không thay thế checkpoint
bị thiếu trong kết luận về tái lập.

| File | Vai trò / phương pháp | MiB | Trạng thái |
| --- | --- | ---: | --- |
| `history/UNET/crag/last_epoch_80.pth` | model: GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 124.4 | Đường dẫn được main run tham chiếu |
| `history/UNET/deynet_crag/deynet_last_40.pth` | model: DeTTA | 158.8 | Đường dẫn được main run tham chiếu |
| `history/UNET/deynet_isic/deynet_last_40.pth` | model: DeTTA | 158.8 | Đường dẫn được main run tham chiếu |
| `history/UNET/deynet_lits/deynet_last_20.pth` | model: DeTTA | 158.8 | Đường dẫn được main run tham chiếu |
| `history/UNET/deynet_mmwhs_mr/deynet_last_40.pth` | model: DeTTA | 158.8 | Đường dẫn được main run tham chiếu |
| `history/UNET/deynet_shenzhen/deynet_last_40.pth` | model: DeTTA | 158.8 | Đường dẫn được main run tham chiếu |
| `history/UNET/deynet_tn3k/deynet_last_40.pth` | model: DeTTA | 158.8 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_crag/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_isic/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_lits/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_mmwhs_mr/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_shenzhen/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_tn3k/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_tu_crag/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_tu_isic/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_tu_lits/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_tu_mmwhs_ctsrc/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_tu_mmwhs_mr/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_tu_shenzhen/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/energy_tu_tn3k/energy_last.pth` | energy: PTEA | 16.5 | Đường dẫn được main run tham chiếu |
| `history/UNET/isic/last_epoch_80.pth` | model: GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 124.4 | Đường dẫn được main run tham chiếu |
| `history/UNET/lits/last_epoch_30.pth` | model: GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 124.4 | Bản còn lại; chưa tương đương |
| `history/UNET/mmwhs_mr/last_epoch_40.pth` | model: EATA, GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 124.4 | Bản còn lại; chưa tương đương |
| `history/UNET/prep_crag/prep_last_50.pth` | model: Prep-noadapt | 126.7 | Đường dẫn được main run tham chiếu |
| `history/UNET/prep_isic/prep_last_50.pth` | model: Gated-GDA, Prep-noadapt | 126.7 | Đường dẫn được main run tham chiếu |
| `history/UNET/prep_shenzhen/prep_last_50.pth` | model: Prep-noadapt | 126.7 | Đường dẫn được main run tham chiếu |
| `history/UNET/prep_tn3k/prep_last_50.pth` | model: Prep-noadapt | 126.7 | Đường dẫn được main run tham chiếu |
| `history/UNET/shapedict_crag/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/UNET/shapedict_crag/shapedict_last_50.pth` | model: ShapeDict | 128.1 | Đường dẫn được main run tham chiếu |
| `history/UNET/shapedict_isic/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/UNET/shapedict_isic/shapedict_last_50.pth` | model: ShapeDict | 128.1 | Đường dẫn được main run tham chiếu |
| `history/UNET/shapedict_lits/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/UNET/shapedict_lits/shapedict_last_25.pth` | model: ShapeDict | 128.1 | Đường dẫn được main run tham chiếu |
| `history/UNET/shapedict_mmwhs_mr/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/UNET/shapedict_mmwhs_mr/shapedict_last_50.pth` | model: ShapeDict | 128.1 | Đường dẫn được main run tham chiếu |
| `history/UNET/shapedict_shenzhen/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/UNET/shapedict_shenzhen/shapedict_last_50.pth` | model: ShapeDict | 128.1 | Đường dẫn được main run tham chiếu |
| `history/UNET/shapedict_tn3k/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/UNET/shapedict_tn3k/shapedict_last_50.pth` | model: ShapeDict | 128.1 | Đường dẫn được main run tham chiếu |
| `history/UNET/shenzhen/last_epoch_80.pth` | model: GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 124.4 | Đường dẫn được main run tham chiếu |
| `history/UNET/tn3k/last_epoch_80.pth` | model: GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 124.4 | Đường dẫn được main run tham chiếu |
| `history/UNET_PREP/lits/prep_last_25.pth` | model: Gated-GDA, Prep-noadapt | 126.7 | Đường dẫn được main run tham chiếu |
| `history/UNET_PREP/mmwhs_mr/prep_last_50.pth` | model: Gated-GDA, Prep-noadapt | 126.7 | Đường dẫn được main run tham chiếu |
| `history/deynet_crag/deynet_last_40.pth` | model: DeTTA | 430.0 | Đường dẫn được main run tham chiếu |
| `history/deynet_isic/deynet_last_40.pth` | model: DeTTA | 430.0 | Đường dẫn được main run tham chiếu |
| `history/deynet_lits/deynet_last_40.pth` | model: DeTTA | 430.0 | Đường dẫn được main run tham chiếu |
| `history/deynet_mmwhs_ct/deynet_last_40.pth` | model: DeTTA | 430.0 | Đường dẫn được main run tham chiếu |
| `history/deynet_mmwhs_mr/deynet_last_40.pth` | model: DeTTA | 430.0 | Đường dẫn được main run tham chiếu |
| `history/deynet_shenzhen/deynet_last_40.pth` | model: DeTTA | 430.0 | Đường dẫn được main run tham chiếu |
| `history/deynet_tn3k/deynet_last_40.pth` | model: DeTTA | 430.0 | Đường dẫn được main run tham chiếu |
| `history/prep_crag_p1init/prep_last_50.pth` | model: Gated-GDA, Prep-noadapt | 805.5 | Đường dẫn được main run tham chiếu |
| `history/prep_isic_p1init/prep_last_50.pth` | model: Gated-GDA, Prep-noadapt | 805.5 | Đường dẫn được main run tham chiếu |
| `history/prep_lits_p1init/prep_last_25.pth` | model: Gated-GDA, Prep-noadapt | 805.5 | Đường dẫn được main run tham chiếu |
| `history/prep_mmwhs_ct_p1init/prep_last_50.pth` | model: Gated-GDA, Prep-noadapt | 805.5 | Đường dẫn được main run tham chiếu |
| `history/prep_mmwhs_mr_p1init/prep_last_50.pth` | model: Gated-GDA, Prep-noadapt | 805.5 | Đường dẫn được main run tham chiếu |
| `history/prep_shenzhen_p1init/prep_last_50.pth` | model: Gated-GDA, Prep-noadapt | 805.5 | Đường dẫn được main run tham chiếu |
| `history/prep_tn3k_p1init/prep_last_50.pth` | model: Gated-GDA, Prep-noadapt | 805.5 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_crag/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_crag/shapedict_last_50.pth` | model: ShapeDict | 404.3 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_isic/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_isic/shapedict_last_50.pth` | model: ShapeDict | 404.3 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_lits/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_lits/shapedict_last_25.pth` | model: ShapeDict | 404.3 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_mmwhs_ctsrc/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_mmwhs_ctsrc/shapedict_last_50.pth` | model: ShapeDict | 404.3 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_mmwhs_mr/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_mmwhs_mr/shapedict_last_50.pth` | model: ShapeDict | 404.3 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_shenzhen/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_shenzhen/shapedict_last_50.pth` | model: ShapeDict | 404.3 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_tn3k/dictionary.npy` | dictionary: ShapeDict | 1.7 | Đường dẫn được main run tham chiếu |
| `history/shapedict_tu_tn3k/shapedict_last_50.pth` | model: ShapeDict | 404.3 | Đường dẫn được main run tham chiếu |
| `history/transunet_crag_stage1/last_epoch_101.pth` | model: EATA, GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 401.8 | Đường dẫn được main run tham chiếu |
| `history/transunet_isic_stage1/last_epoch_101.pth` | model: EATA, GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 401.8 | Đường dẫn được main run tham chiếu |
| `history/transunet_lits_stage1_gray/last_epoch_50.pth` | model: EATA, GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 401.8 | Đường dẫn được main run tham chiếu |
| `history/transunet_mmwhs_ct_stage1/last_epoch_40.pth` | model: GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 401.8 | Bản còn lại; chưa tương đương |
| `history/transunet_mmwhs_mr_stage1/last_epoch_40.pth` | model: EATA, GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 401.8 | Bản còn lại; chưa tương đương |
| `history/transunet_shenzhen_stage1/last_epoch_100.pth` | model: EATA, GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 401.8 | Đường dẫn được main run tham chiếu |
| `history/transunet_tn3k_stage1/last_epoch_101.pth` | model: EATA, GraTa, PTEA, Phase1-noadapt, ShapeMoment, Tent | 401.8 | Đường dẫn được main run tham chiếu |

## Tải và kiểm tra

```bash
git lfs pull
python3 script/verify_main_checkpoints.py --sha256
python3 script/verify_main_checkpoints.py --require-exact
```

Lệnh đầu chỉ tải được sau khi các object LFS đã được push thành công. `--require-exact`
hiện trả exit code **2** vì còn 7 đường dẫn gốc bị thiếu; kiểm tra 78 artifact được chọn
vẫn có thể đạt. Exit code **1** chỉ lỗi thiếu/sai kích thước/sai hash trong bộ đã chọn.

Xem [REPRODUCING_MAIN_RESULTS.md](REPRODUCING_MAIN_RESULTS.md) để thiết lập dataset,
môi trường và các cờ đánh giá quan trọng. Dataset, pretrained ImageNet và checkpoint
ngoài danh sách vẫn nằm ngoài Git.
