# Khảo sát SigLIP-So400m-384 và MedSigLIP-448 trong phân loại ảnh zero-shot

Mã nguồn thực nghiệm cho đồ án môn **Xử lý ảnh và video số** — Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM.

- **Đề tài:** Khảo sát Vision-Language Model SigLIP và ứng dụng mở rộng thành các VLM chuyên y khoa như MedSigLIP
- **Giảng viên hướng dẫn:** TS. Lý Quốc Ngọc
- **Nhóm thực hiện:**
  - Huỳnh Chí Thoại (24120457)
  - Lý Thái Thuận (24120460)
  - Đặng Nhật Trường (24120481)

## 1. Phạm vi thực nghiệm

Giữ cố định trọng số của hai checkpoint cùng kiến trúc ViT-So400m/14 (`float32`, không huấn luyện lại):

- `google/siglip-so400m-patch14-384` (ảnh `384x384`, 729 ô ảnh)
- `google/medsiglip-448` (ảnh `448x448`, 1024 ô ảnh)

Các phần chính trong mã nguồn:

1. Đối chiếu cấu hình, tokenizer, tham số `(lambda, t, b)` và tensor nhánh văn bản giữa hai checkpoint.
2. Phân loại đơn nhãn zero-shot trên tập kiểm thử CIFAR-10 (10.000 ảnh, đo Top-1 Accuracy).
3. Phân loại đa nhãn zero-shot trên NIH ChestX-ray14 (chia tập theo `Patient ID`, không trùng bệnh nhân giữa Validation và Test):
   - Đo AUROC từng bệnh lý và Mean AUROC (không dùng ngưỡng).
   - Chọn ngưỡng riêng từng lớp `kappa_j` trên tập Validation, đánh giá Macro-F1 trên Test.
   - So sánh hai bộ câu mô tả cố định (`prompt_v1`, `prompt_v2`).
   - Khảo sát ba chiến lược ngưỡng (`val_per_class`, `val_global_single`, `fixed_prob_0.5`).
   - Lọc 6 ca X-quang tiêu biểu phục vụ phân tích lỗi.
4. Đo chi phí suy luận (thời gian tải mô hình, độ trễ, thông lượng, bộ nhớ GPU cực đại) của cả hai mô hình trên cùng một GPU (`Tesla T4`, `batch_size` 1, 8, 16, 32).

## 2. Cấu trúc thư mục

```text
.
├── README.md                          # Hướng dẫn cấu trúc và cách chạy
├── LINKS.md                           # Liên kết mã nguồn, checkpoint, dữ liệu và tài liệu gốc
├── requirements.txt                   # Danh sách thư viện Python
├── src/
│   ├── config.py                      # Hằng số, checkpoint, seed, resize, hai bộ prompt
│   ├── data.py                        # Tiền xử lý ảnh, lập chỉ mục NIH, chia tập theo Patient ID
│   ├── model_utils.py                 # Nạp checkpoint, mã hóa 64 token, trích xuất Z_I/Z_T, so nhánh text
│   ├── metrics.py                     # Top-1 Acc, AUROC, chọn ngưỡng kappa_j, Macro-F1, lọc ca lỗi
│   └── plotting.py                    # Xuất biểu đồ PNG 300 DPI
├── scripts/
│   ├── 01_inspect_and_cifar10.py      # Thống kê split NIH, kiểm tra nhánh text, CIFAR-10
│   ├── 02_extract_nih_siglip384.py    # Trích xuất embedding NIH cho SigLIP-So400m-384
│   ├── 03_extract_nih_medsiglip448.py # Trích xuất embedding NIH cho MedSigLIP-448
│   ├── 04_benchmark_cost.py           # Đo độ trễ, thông lượng và Peak VRAM trên một GPU
│   └── 05_analyze_and_export.py       # Tổng hợp kết quả và xuất report_assets/
├── notebooks/                         # 5 notebook Kaggle chạy tương ứng với 5 script
├── report_assets/
│   ├── README.md                      # Mô tả các file kết quả
│   ├── experiment_notes.md            # Tóm tắt số liệu chính
│   ├── tables/                        # 8 bảng CSV
│   ├── figures/                       # 9 biểu đồ PNG 300 DPI
│   └── meta/                          # File JSON/TXT cấu hình, thông số và mã băm chia tập
└── tests/
    └── test_pipeline_logic.py         # Kiểm thử đơn vị chạy trên CPU
```

## 3. Môi trường và dữ liệu

Cài đặt thư viện:

```bash
pip install -r requirements.txt
```

- **Checkpoint Hugging Face:** `google/medsiglip-448` là kho có điều kiện truy cập (*gated repository*). Cần đăng ký chấp nhận điều khoản *Health AI Developer Foundations* và tạo biến môi trường (hoặc Kaggle Secret) tên `HF_TOKEN`.
- **Dữ liệu:** CIFAR-10 tự động tải qua `torchvision`; NIH ChestX-ray14 gắn trực tiếp từ dataset Kaggle `nih-chest-xrays/data` (chi tiết đường dẫn tại [LINKS.md](LINKS.md)).

## 4. Hướng dẫn chạy lại

### Chạy bằng Kaggle Notebooks

Các notebook trong `notebooks/` tự lấy mã nguồn từ GitHub, kiểm tra thư viện và đọc `HF_TOKEN` từ Kaggle Secrets (bật `Internet = On` và GPU `T4 x1` hoặc `P100`):

1. `01_kaggle_inspect_and_cifar10.ipynb` — gắn `HF_TOKEN` (tùy chọn gắn thêm `nih-chest-xrays/data`).
2. `02_kaggle_extract_nih_siglip384.ipynb` — gắn `nih-chest-xrays/data`.
3. `03_kaggle_extract_nih_medsiglip448.ipynb` — gắn `nih-chest-xrays/data` và `HF_TOKEN`.
4. `04_kaggle_benchmark_cost.ipynb` — gắn `HF_TOKEN`, chạy cả hai mô hình tuần tự trên cùng một GPU.
5. `05_kaggle_analyze_and_export.ipynb` — chạy trên CPU, gộp đầu ra của 4 notebook trên thành `report_assets/`.

### Chạy bằng dòng lệnh (local)

```bash
python scripts/01_inspect_and_cifar10.py --output_dir outputs/kaggle_01 --batch_size 32
python scripts/02_extract_nih_siglip384.py --nih_data_dir data/raw/nih --output_dir outputs/kaggle_02 --batch_size 32
python scripts/03_extract_nih_medsiglip448.py --nih_data_dir data/raw/nih --output_dir outputs/kaggle_03 --batch_size 32
python scripts/04_benchmark_cost.py --output_dir outputs/kaggle_04 --batch_sizes 1 8 16 32 --warmup 10 --repeats 50
python scripts/05_analyze_and_export.py --outputs_dir outputs --assets_dir report_assets --nih_data_dir data/raw/nih
```

Các script `01`–`03` hỗ trợ cờ `--max_samples 64` để kiểm tra nhanh trước khi chạy toàn bộ dữ liệu.

## 5. Kết quả và kiểm thử

- Toàn bộ bảng số liệu, biểu đồ và thông số cấu hình đã chạy được lưu trong `report_assets/` (xem mô tả chi tiết tại [report_assets/README.md](report_assets/README.md) và tóm tắt số liệu tại [report_assets/experiment_notes.md](report_assets/experiment_notes.md)).
- Chạy kiểm thử logic (không cần GPU):

```bash
python -m unittest discover -s tests -v
```
