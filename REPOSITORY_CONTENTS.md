# Nội dung lưu trên GitHub

Repo giữ mã nguồn và bằng chứng của các thí nghiệm đã chạy. Điểm bắt đầu để
đọc kết quả là [MAIN_RESULTS.md](MAIN_RESULTS.md); [README.md](README.md) có
bảng chi tiết, các thí nghiệm đối chứng và ablation. Các con số được giữ nguyên
từ bản làm việc hiện có, không phải kết quả chạy lại khi đưa repo lên GitHub.

## Được đưa vào Git

- Entrypoint train/test, `adapt/`, `model/`, `utils/` và `prep_mmwhs.py`.
- Script thí nghiệm trong `script/`, gồm baseline, sweep, prep và đánh giá 3D.
- `README.md`, `MAIN_RESULTS.md`, tài liệu kiến trúc, license và các danh sách
  chia tập dữ liệu có trong mã nguồn.
- `log.txt`, `tta_test_log.txt`, `result_analysis.txt` hiện có dưới `history/`,
  giữ đường dẫn gốc để đối chiếu báo cáo. Bao gồm log main run, baseline,
  ablation, sweep và các lần chạy chưa hoàn tất; không phải mọi log đều là
  một kết quả hợp lệ. Dùng run được báo cáo trích dẫn khi kiểm tra số liệu.
- Code vẽ hình và hình PNG/PDF trong `figures/`, sơ đồ trong `images/`,
  hình minh họa kết quả trong `samples/`, `best-sample/` và notebook trực quan.
- Toàn bộ **119 checkpoint `.pth` và 14 shape dictionary `.npy`** trong
  `history/`, khoảng **51,0 GiB**, được lưu qua Git LFS.
  [ALL_CHECKPOINTS.md](ALL_CHECKPOINTS.md) ghi rõ phạm vi; manifest
  `artifacts/main_checkpoints.json` kiểm kê 78 file main result.
  [MAIN_CHECKPOINTS.md](MAIN_CHECKPOINTS.md) ghi rõ 7 đường dẫn checkpoint
  gốc của main run bị thiếu và các bản còn lại chưa được chứng minh tương đương.

## Chỉ giữ trên máy

- Dataset nằm ngoài repo và các thư mục dữ liệu nếu được thêm vào sau này.
- `pretrained/`, dữ liệu trung gian `.npz`, TensorBoard events và đầu ra nhị
  phân trong `history/` khác với log, checkpoint `.pth` và dictionary `.npy`.
- Cache Python/notebook, môi trường ảo và `figures/_cache/`.
- Cấu hình agent, thông tin xác thực, script cài agent và công cụ chuyển server.
- `.local-backups/`: metadata Git của bản làm việc trước khi chuyển sang repo mới.

Các file bị loại khỏi Git vẫn nằm trên máy; không xóa checkpoint, dữ liệu
hay log thí nghiệm. `.gitignore` cho phép ba tên log văn bản nêu trên cùng
toàn bộ `.pth`/`.npy` trong `history/` đi vào Git LFS.

## Tái lập trên máy khác

Clone repo cần tải các object Git LFS và chuẩn bị dataset để đánh giá.
Đặt `GSTU_DATA_ROOT` đến thư mục chứa `GSTransUNet/`,
`Pathology/`, `MMWHS/`; đặt `GSTU_VIT_NPZ` nếu pretrained ViT nằm ở vị trí khác.
Toàn bộ checkpoint được tải bằng `git lfs pull`; những checkpoint gốc bị
thiếu vẫn cần tìm lại để tái lập chính xác các run liên quan. Pretrained gốc
cần khi huấn luyện lại từ đầu. Xem `REPRODUCING_MAIN_RESULTS.md` để kiểm tra
bộ file và chạy ví dụ đánh giá.

Môi trường đã dùng được ghi trong `CLAUDE.md` (Python 3.10, PyTorch 2.0.1,
CUDA 11.8). `model/requirements.txt` là cấu hình upstream cũ, không phải bản
khóa phụ thuộc của các thí nghiệm hiện tại. Nhiều runner vẫn dùng đường dẫn
`/mnt/disk1/namnp/Exp-TransUNet` và môi trường Conda của máy gốc; điều chỉnh
các đường dẫn này khi chạy trên máy khác. Lệnh `python check_setup.py` kiểm tra
các phụ thuộc, GPU, dataset và pretrained sau khi thiết lập môi trường.
