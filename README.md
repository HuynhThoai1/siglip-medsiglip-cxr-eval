# Mã nguồn thực nghiệm: SigLIP-So400m-384 vs MedSigLIP-448

Bộ mã nguồn thực hiện đầy đủ các thí nghiệm đã cam kết trong Chương 1–3 của báo cáo đồ án **"Khảo sát Vision-Language Model SigLIP và ứng dụng mở rộng thành các VLM chuyên y khoa như MedSigLIP"**. Thiết kế tối ưu để chạy **song song trên 4 tài khoản Kaggle** ở độ chính xác gốc `float32` (`USE_AMP_FP16 = False`).

## 1. Cấu trúc thư mục

```text
code/
├── README.md                          # Hướng dẫn chạy trên Kaggle & tổng hợp kết quả
├── requirements.txt                   # Thư viện cần thiết
├── data/
│   ├── raw/                           # Dữ liệu gốc khi chạy local (bỏ qua trong git)
│   └── processed/                     # Danh sách chia tập NIH, thống kê split, prompts.json
├── src/                               # 5 module cốt lõi (gọn, rõ ràng, dễ đọc)
│   ├── config.py                      # Hằng số, checkpoint, seed, resize, 2 bộ prompt cố định
│   ├── data.py                        # Chia tập NIH theo Patient ID, Dataset PyTorch
│   ├── model_utils.py                 # Nạp model, pad 64 token, trích xuất Z_I/Z_T, so nhánh text
│   ├── metrics.py                     # Top-1 Acc, AUROC, chọn ngưỡng κ_j, Macro-F1, ablation
│   └── plotting.py                    # Vẽ biểu đồ 300 DPI đồng bộ màu sắc Chương 2–3
├── scripts/                           # 5 script chạy từng bước (có cờ --max_samples)
│   ├── 01_inspect_and_cifar10.py      # Kaggle #1: Split stats + So nhánh text + CIFAR-10
│   ├── 02_extract_nih_siglip384.py    # Kaggle #2: Trích xuất Z_I & Z_T (SigLIP-So400m-384)
│   ├── 03_extract_nih_medsiglip448.py # Kaggle #3: Trích xuất Z_I & Z_T (MedSigLIP-448)
│   ├── 04_benchmark_cost.py           # Kaggle #4: Đo Latency, Throughput, Peak VRAM (1 GPU)
│   └── 05_analyze_and_export.py       # Bước 5 (CPU): Gộp kết quả & xuất report_assets/
├── notebooks/                         # 5 notebook Kaggle mỏng bọc trực tiếp scripts/
├── outputs/                           # Đầu ra trung gian từ 4 máy Kaggle (kaggle_01..04)
├── report_assets/                     # Gói kết quả bàn giao cho nhóm viết Chương 4–5
│   ├── tables/                        # Bảng số liệu CSV
│   ├── figures/                       # Biểu đồ PNG 300 DPI
│   └── experiment_notes.md            # Ghi chú tổng hợp tự động
└── tests/
    └── test_pipeline_logic.py         # Unit test & smoke test chạy local (không cần GPU)
```

## 2. Chuẩn bị trước khi chạy trên Kaggle (qua GitHub)

Repository công khai: **`https://github.com/HuynhThoai1/siglip-medsiglip-cxr-eval`**

1. **Xin quyền truy cập `google/medsiglip-448`:**
   - Truy cập trang model trên Hugging Face, chấp nhận điều khoản *Health AI Developer Foundations*.
   - Tạo **Read Access Token** và lưu vào **Kaggle Secrets** (*Add-ons → Secrets*) với tên khóa chính xác là `HF_TOKEN` (bật nút toggle cho notebook).
2. **Import notebook trực tiếp từ GitHub (không cần nén zip upload code):**
   - Trên mỗi tài khoản Kaggle: *File → Import Notebook → GitHub*, dán link repo và chọn notebook tương ứng (`notebooks/01_*.ipynb` .. `05_*.ipynb`), **hoặc** upload trực tiếp file `.ipynb`.
   - Khi chạy, cell đầu tiên của mỗi notebook sẽ tự `git clone` (hoặc `git pull --ff-only`) bản code mới nhất về `/kaggle/working/siglip-medsiglip-cxr-eval`.
3. **Bật Internet & GPU đồng bộ trên 4 tài khoản:**
   - Bật **Internet = On** (để `git clone` và tải checkpoint từ Hugging Face).
   - Chọn cùng loại GPU (**`T4 x1`** hoặc **`P100`**) trên cả 4 máy.
   - Kaggle #4 **bắt buộc** chạy cả 2 model trong cùng 1 phiên trên 1 GPU (`cuda:0`) để so sánh Latency/VRAM công bằng.
4. **Gắn dataset NIH ChestX-ray14 (`nih-chest-xrays/data`):**
   - Bắt buộc gắn trên **Kaggle #2** và **Kaggle #3**.
   - Khuyến nghị gắn thêm trên **Kaggle #1** (để xuất sớm thống kê phân bố nhãn & `split_sha256`).
   - Không cần gắn trên **Kaggle #4** (benchmark dùng tensor giả lập).

## 3. Quy trình chạy song song 4 máy Kaggle

| Máy Kaggle | Notebook | Dataset gắn kèm | Secret `HF_TOKEN` | Đầu ra lưu về |
| :--- | :--- | :--- | :--- | :--- |
| **Kaggle #1** | `01_kaggle_inspect_and_cifar10.ipynb` | `nih-chest-xrays/data` *(khuyến nghị)* | **Bắt buộc** | `/kaggle/working/outputs/kaggle_01/` |
| **Kaggle #2** | `02_kaggle_extract_nih_siglip384.ipynb` | `nih-chest-xrays/data` *(bắt buộc)* | Tùy chọn | `/kaggle/working/outputs/kaggle_02/` |
| **Kaggle #3** | `03_kaggle_extract_nih_medsiglip448.ipynb` | `nih-chest-xrays/data` *(bắt buộc)* | **Bắt buộc** | `/kaggle/working/outputs/kaggle_03/` |
| **Kaggle #4** | `04_kaggle_benchmark_cost.ipynb` | Không cần | **Bắt buộc** | `/kaggle/working/outputs/kaggle_04/` |

> **Mẹo kiểm thử nhanh (1 phút):** Trước khi chạy toàn bộ ~38.000 ảnh NIH, hãy bỏ comment dòng `--max_samples 64` ở cell chạy script trong từng notebook để xác nhận `HF_TOKEN`, đường dẫn ảnh NIH và output hoạt động đúng. Sau đó chạy lại dòng full.

## 4. Gom kết quả và xuất `report_assets/`

Sau khi 4 máy hoàn tất:
1. Tải 4 thư mục đầu ra về đặt đúng vào:
   - `code/outputs/kaggle_01/`
   - `code/outputs/kaggle_02/`
   - `code/outputs/kaggle_03/`
   - `code/outputs/kaggle_04/`
2. Chạy bước 5 (CPU, chỉ mất ~10–30 giây) bằng `notebooks/05_kaggle_analyze_and_export.ipynb` hoặc lệnh local:
   ```bash
   python scripts/05_analyze_and_export.py --outputs_dir outputs --assets_dir report_assets
   ```
   *(Tùy chọn truyền thêm `--nih_data_dir /duong/dan/nih` để vẽ luôn lưới 6 phim X-quang phân tích lỗi định tính.)*
3. Script sẽ tự động:
   - Kiểm tra chéo mã băm `split_sha256` giữa Kaggle #1, #2, #3 để đảm bảo **khớp 100% cùng tập Val và Test**.
   - Xuất toàn bộ bảng `.csv` vào `report_assets/tables/`.
   - Xuất toàn bộ biểu đồ 300 DPI `.png` vào `report_assets/figures/`.
   - Sinh báo cáo tóm tắt tự động `report_assets/experiment_notes.md`.

## 5. Kiểm thử logic trên máy local

```bash
python -m unittest discover -s tests -v
```
