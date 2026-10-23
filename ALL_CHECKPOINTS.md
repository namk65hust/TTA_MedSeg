# Checkpoint được lưu trong repo

Repo đưa **toàn bộ checkpoint huấn luyện `.pth` và shape dictionary `.npy`**
từ thư mục `history/` vào Git LFS. Phạm vi hiện tại gồm 119 checkpoint và 14
dictionary, tổng **54.751.679.311 byte (51,0 GiB)**. Các log văn bản trong
`history/` cũng được giữ để đối chiếu cấu hình và kết quả.

Phạm vi này gồm checkpoint của mọi run hiện còn trên máy: main result,
baseline, ablation, sweep, model Phase 1, prep, energy và ShapeDict. Không
đưa dataset, pretrained ImageNet `.npz`, TensorBoard event, cache hoặc ảnh
dự đoán sinh ra trong quá trình đánh giá vào Git.

## Tải và kiểm tra

Sau khi các object LFS đã được push thành công, tải chúng bằng:

```bash
git lfs pull
git lfs fsck
python3 script/verify_main_checkpoints.py --sha256
```

`verify_main_checkpoints.py` xác minh kích thước và SHA-256 các file trong
manifest main result. Các pointer Git LFS cũng chứa SHA-256 cho toàn bộ
checkpoint còn lại.

## Giới hạn main result

Một số log main run tham chiếu `best_model.pth` hoặc checkpoint prep ở đường
dẫn cũ không còn trên máy. Commit lưu mọi checkpoint còn hiện hữu tại đúng
đường dẫn hiện tại; không đổi tên một bản khác thành file đã mất. Xem
[MAIN_CHECKPOINTS.md](MAIN_CHECKPOINTS.md) để biết run bị ảnh hưởng và các
bản thay thế chưa được xác minh tương đương.
