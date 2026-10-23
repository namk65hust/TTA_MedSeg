# Main results — ResUNet và TransUNet

Cập nhật ngày 18/10/2026. Báo cáo gồm đúng hai bảng theo backbone; loại SAR và CoTTA khỏi danh sách baseline theo yêu cầu.

Nguồn: các bảng consolidated trong [README.md](README.md), đối chiếu log experiment dưới `history/UNET/`, `history/TU_CMP/` và `history/3D/`. Số liệu 2D giữ theo README; số liệu 3D lấy độ chính xác trong log của các main run tương ứng. Đây là tổng hợp các run đã có, chưa chạy lại experiment.

Kiểm kê checkpoint khi chuẩn bị Git: 124 ô kết quả khớp log hoàn tất; bộ Git LFS chọn 65 checkpoint và 13 dictionary hiện hữu. Có 7 đường dẫn checkpoint trong log không còn tồn tại, ảnh hưởng 25 main run; chưa thể khẳng định tái lập đầy đủ bảng từ bộ hiện tại. Xem [MAIN_CHECKPOINTS.md](MAIN_CHECKPOINTS.md) và [hướng dẫn tái lập](REPRODUCING_MAIN_RESULTS.md).

- Cột 2D: **Dice ↑ / Jaccard ↑**. Cột 3D: **Dice3D ↑ / HD95 ↓**.
- HD95 tính bằng pixel tại lưới đánh giá 224, giả định isotropic; không phải mm theo spacing gốc.
- Mean Dice chỉ tính trên bốn cặp 2D, từ các giá trị hiển thị; không gộp với Dice3D.
- In đậm là giá trị tốt nhất của từng metric trong các phương pháp còn hiển thị, kể cả prep-noadapt. Đồng hạng được xác định ở độ chính xác hiển thị.
- `—`: chưa có kết quả trong nhóm main result được tổng hợp; không có nghĩa là phương pháp không được triển khai.
- Trong hai bảng, Phase1-noadapt dùng source statistics cho các cặp 2D; các cột 3D dùng baseline batch-stat/AdaBN, không cập nhật trọng số bằng gradient.

## ResUNet — ResNet50-UNet

| Phương pháp | ISIC→PH2 (D/J) | TN3K→DDTI (D/J) | Shenzhen→Montgomery (D/J) | CRAG→GlaS (D/J) | MRI→CT (D3D/H) | LiTS→IRCADb (D3D/H) | Mean Dice 2D |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase1-noadapt | 0.9225 / 0.8618 | 0.6620 / 0.5580 | 0.8815 / 0.7922 | 0.6217 / 0.4957 | 0.5019 / 67.28 | 0.4253 / 79.13 | 0.7719 |
| Prep-noadapt | 0.9291 / 0.8724 | 0.6559 / 0.5514 | 0.8991 / 0.8214 | 0.6442 / 0.5272 | **0.5124** / 79.49 | **0.4608** / 69.68 | 0.7821 |
| Tent | 0.8829 / 0.8079 | 0.6809 / 0.5604 | 0.9387 / 0.8904 | 0.7753 / 0.6478 | 0.5018 / 67.33 | 0.4255 / 79.14 | 0.8195 |
| EATA | — | — | — | — | 0.5019 / 67.28 | — | — |
| ShapeMoment | 0.8827 / 0.8076 | 0.6811 / 0.5606 | 0.9387 / 0.8904 | 0.7752 / 0.6477 | 0.5020 / 67.31 | 0.4252 / 79.14 | 0.8194 |
| GraTa | 0.8828 / 0.8078 | 0.6810 / 0.5605 | 0.9386 / 0.8902 | 0.7752 / 0.6478 | 0.5020 / 67.28 | 0.4253 / 79.13 | 0.8194 |
| DeTTA | 0.8975 / 0.8295 | 0.7065 / 0.5864 | 0.9227 / 0.8713 | 0.8042 / 0.6874 | 0.4947 / 63.47 | 0.4573 / 79.64 | 0.8327 |
| PTEA | 0.8539 / 0.7670 | 0.5564 / 0.4702 | 0.9318 / 0.8855 | 0.7868 / 0.6662 | 0.5022 / 67.31 | 0.4256 / 79.11 | 0.7822 |
| ShapeDict | 0.8915 / 0.8118 | 0.6841 / 0.5637 | **0.9486 / 0.9051** | **0.8259 / 0.7203** | 0.4139 / **61.72** | 0.3970 / **48.49** | 0.8375 |
| Gated-GDA (proposal) | **0.9295 / 0.8731** | **0.7299 / 0.6156** | 0.9324 / 0.8804 | 0.7815 / 0.6567 | 0.5119 / 79.48 | **0.4608** / 69.72 | **0.8433** |

Cấu hình chính của ResUNet:

- Backbone: ResNet50 pretrained ImageNet + UNet decoder; thích nghi BN affine.
- Phase 1 trên bốn nguồn 2D: 80 epoch, batch 16. Prep: khởi tạo từ Phase 1, 50 epoch, batch 16.
- MM-WHS nguồn MR: Phase 1 40 epoch, batch 16, chọn `best_model.pth`; prep 50 epoch, batch 16, chọn `prep_last_50.pth`.
- LiTS: Phase 1 30 epoch, batch 16, chọn `best_model.pth`; prep dùng `prep_last_25.pth`, batch 8.
- Tent, ShapeMoment, DeTTA, ShapeDict: TTA LR `1e-5`, 5 bước. GraTa trên bốn cặp 2D: LR `1e-4`, 1 bước. PTEA trên bốn cặp 2D: LR `1e-2`, 10 bước. Các baseline 3D được liệt kê dùng LR `1e-5`, 5 bước, gồm EATA, GraTa và PTEA.
- Gated-GDA trên ISIC→PH2: LR `1e-5`, 5 bước, **giữ source BN statistics** (`--gda_keep_bn_stats`). Trên TN3K→DDTI, Shenzhen→Montgomery và CRAG→GlaS: LR `1e-4`, 5 bước, target-batch BN statistics. Hai cặp 3D: LR `1e-5`, 5 bước, target-batch BN statistics.
- EATA 2D chỉ được README báo cáo trong control keep-BN, chưa ghép vào bảng main: Dice theo thứ tự bốn cặp là `0.9227 / 0.6617 / 0.8814 / 0.6217`; LR `1e-5`, 5 bước, giữ source BN statistics.
- CT→MR ResUNet chưa được tổng hợp trong README nên không thêm cột kết quả vào bảng này.

Run đối chiếu: `history/UNET/{noadapt,bl_tent,bl_shape_moment,bl_grata,bl_detta,pttea,shapedict_std}_<src>_to_<tgt>/`; prep-noadapt dùng `history/UNET/prepna2d_<src>/`. Proposal dùng `ugda_isic_lr1e5_keepbn`, `ugda_tn3k_lr1e4`, `ugda_shenzhen_lr1e4`, `ugda_crag_lr1e4`. Hai cặp 3D dùng `history/3D/mmwhs_u_<method>/` và `history/3D/lits_u_<method>/`.

## TransUNet — R50 + ViT-B/16

| Phương pháp | ISIC→PH2 (D/J) | TN3K→DDTI (D/J) | Shenzhen→Montgomery (D/J) | CRAG→GlaS (D/J) | MRI→CT (D3D/H) | LiTS→IRCADb (D3D/H) | CT→MR (D3D/H) | Mean Dice 2D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase1-noadapt | 0.9235 / 0.8643 | 0.6778 / 0.5749 | 0.9573 / 0.9191 | 0.8591 / 0.7661 | 0.4204 / 29.21 | 0.2384 / 69.03 | 0.2614 / 40.68 | 0.8544 |
| Prep-noadapt | 0.9229 / 0.8627 | **0.7398 / 0.6366** | **0.9632 / 0.9299** | 0.8628 / 0.7702 | 0.4899 / 30.10 | 0.2519 / 57.86 | 0.2829 / **38.70** | **0.8722** |
| Tent | **0.9255 / 0.8676** | 0.6718 / 0.5703 | 0.9572 / 0.9189 | 0.8615 / 0.7698 | 0.2914 / 45.05 | 0.1591 / 70.98 | 0.2066 / 44.55 | 0.8540 |
| EATA | 0.9241 / 0.8652 | 0.6762 / 0.5736 | 0.9573 / 0.9191 | 0.8599 / 0.7673 | 0.3116 / 44.01 | 0.1693 / 70.49 | — | 0.8544 |
| ShapeMoment | 0.9238 / 0.8649 | 0.6839 / 0.5807 | 0.9561 / 0.9168 | **0.8641 / 0.7728** | 0.3633 / 31.61 | 0.2076 / 69.50 | 0.2468 / 44.42 | 0.8570 |
| GraTa | 0.9236 / 0.8644 | 0.6777 / 0.5748 | 0.9574 / 0.9191 | 0.8591 / 0.7661 | 0.3189 / 43.67 | 0.1736 / 70.21 | 0.2190 / 44.78 | 0.8544 |
| DeTTA | 0.8108 / 0.6916 | 0.6547 / 0.5268 | 0.9541 / 0.9138 | 0.8469 / 0.7536 | 0.0782 / 84.06 | 0.2169 / 59.63 | 0.0807 / 62.71 | 0.8166 |
| PTEA | 0.9226 / 0.8627 | 0.6663 / 0.5659 | 0.9547 / 0.9144 | 0.8598 / 0.7672 | 0.2631 / 46.57 | 0.1286 / 72.43 | 0.1775 / 46.32 | 0.8508 |
| ShapeDict | 0.9109 / 0.8440 | 0.7107 / 0.6044 | 0.9426 / 0.8926 | 0.8588 / 0.7679 | 0.1642 / 60.43 | 0.1058 / **57.54** | 0.0232 / 48.31 | 0.8558 |
| Gated-GDA (proposal) | 0.9235 / 0.8637 | 0.7380 / 0.6353 | **0.9632 / 0.9299** | 0.8627 / 0.7695 | **0.5088 / 28.87** | **0.2538** / 58.06 | **0.2879** / 38.97 | 0.8719 |

Cấu hình chính của TransUNet:

- Backbone: R50 + ViT-B/16, khởi tạo ImageNet; thích nghi LN+GN affine. Decoder vẫn có BatchNorm; lựa chọn `ln gn` không cập nhật affine của các BN này.
- Phase 1 trên ISIC/TN3K/CRAG dùng checkpoint epoch 101; Shenzhen dùng epoch 100. Batch mặc định theo runner là 8. Prep khởi tạo từ Phase 1, dùng checkpoint epoch 50, batch 8.
- MM-WHS hai chiều: mỗi miền nguồn có Phase 1 riêng, 40 epoch, batch 12; main run chọn `best_model.pth`. Prep 50 epoch, batch 4, dùng `prep_last_50.pth`.
- LiTS: Phase 1 dùng `history/transunet_lits_stage1_gray/last_epoch_50.pth`; prep dùng `history/prep_lits_p1init/prep_last_25.pth`, batch 8.
- Các adapter trong bảng dùng TTA LR `1e-5`, 5 bước, ngoại trừ GraTa trên bốn cặp 2D dùng 1 bước. GraTa trên ba cặp 3D dùng 5 bước.
- Reset episodic cho các main run, **ngoại trừ ShapeDict CT→MR**: log ghi `shapedict_online=True`, chạy continual. ShapeDict trên bốn cặp 2D, MRI→CT và LiTS→IRCADb dùng episodic.

Run đối chiếu: `history/TU_CMP/tu_<method>_<src>_to_<tgt>/`; PTEA và ShapeDict dùng `history/TU_CMP/{pttea,shapedict}_<src>_to_<tgt>/`. Các cặp 3D dùng `history/3D/{mmwhs_t,lits_t,mmwhs_ct2mr_t}_<method>/`.

## Cấu hình chung và ghi chú tái lập

- Đánh giá: segmentation nhị phân, input mạng `224×224`, seed `1234`, một ảnh/lát cắt mỗi batch dữ liệu, ba kích thước `224/256/288` và sáu view identity/rotation/flip. `tta_steps` tính cho mỗi lần gọi adapter; evaluator gọi ba lần cho ba scale. Các cặp MM-WHS 3D dùng 4 volume đích, LiTS→IRCADb dùng 20 volume.
- Phase 1 và prep: SGD, LR `0.01`, momentum `0.9`, weight decay `1e-4`, poly power `0.9`. Segmentation loss là `0.5 CE + 0.5 Dice`. Prep thêm SDF weight `5`, global descriptor weight `1`, transformation-consistency weight `1`, dual consistency ramp-up; AMP và gradient clipping `10`.
- GDM sử dụng `fg_ratio`, `centroid`, `moments2`, `boundary_area`, dự đoán mean và log-variance. Gated-GDA dùng `ggda_mode=full`, teacher frozen, episodic, các weight `(entropy, sdf-seg, global, view, anchor) = (1,1,1,1,0)`, `ggda_num_aug=4`, `ggda_gate_skip_thresh=0.1`, `gda_ent_thresh=0.5`, `gda_min_fg=0.005`. Main run không dùng EMA/BYOL. Optimizer thích nghi của các phương pháp còn trong bảng là Adam.
- Tent/EATA/ShapeMoment/GraTa bắt đầu từ Phase 1. DeTTA dùng model đã train thêm denoising; PTEA dùng Phase 1 kèm shape-energy model; ShapeDict dùng model và dictionary đã học từ nguồn; gated-GDA dùng prep checkpoint. Prep-noadapt không cập nhật gradient.
- Các main run LiTS 3D ghi `ircad_liver_only=False`: giữ cả lát cắt không có foreground. CLI hiện tại tương ứng `--data 3d-ircadb --eval_3d --no-ircad_liver_only`. MM-WHS dùng `--data mmwhs_ct3d --eval_3d` hoặc `--data mmwhs_mr3d --eval_3d`.
- ResUNet MRI→CT với source BN statistics có Dice3D/HD95 `0.1073 / 78.59`; TransUNet tương ứng `0.3191 / 43.67`. Hàng Phase1-noadapt 3D trong hai bảng dùng `--noadapt_batchstat` nên không được coi là hoàn toàn không thích nghi thống kê.
- Gated-GDA ResUNet trên PH2 với target-batch BN chỉ đạt Dice `0.8759`; kết quả `0.9295` trong bảng là run keep-BN. Không diễn giải toàn bộ các cặp proposal là cùng giữ source BN statistics.
- Sửa sai lệch khi chép bảng README: gated-GDA TransUNet LiTS có HD95 **58.06**, không phải 57.5; GraTa TransUNet CRAG→GlaS có Jaccard **0.7661**. Thứ hạng in đậm đã tính lại sau khi lọc baseline.
- ShapeDict TransUNet có 1 volume dự đoán rỗng trên LiTS và 3 volume rỗng trên CT→MR. Evaluator bỏ các HD95 NaN khi tính trung bình; cần đọc HD95 kèm Dice và số volume rỗng.

Các log trực tiếp để kiểm tra các ngoại lệ: [ResUNet PH2 keep-BN](history/UNET/ugda_isic_lr1e5_keepbn/tta_test_log.txt), [TransUNet LiTS gated-GDA](history/3D/lits_t_gatedgda/tta_test_log.txt), [TransUNet CT→MR ShapeDict](history/3D/mmwhs_ct2mr_t_shapedict/tta_test_log.txt). Runner tham chiếu: [UNet baselines](script/run_baseline_tta_unet.sh), [TransUNet suite](script/run_tu_suite.sh), [PTEA UNet](script/run_pttea_track.sh), [GraTa UNet](script/run_grata_unet.sh), [CT→MR TransUNet](script/run_ct2mr_eval.sh).
