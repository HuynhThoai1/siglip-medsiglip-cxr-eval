# Mô tả các file kết quả thực nghiệm

Thư mục này lưu toàn bộ bảng số liệu (`.csv`), biểu đồ 300 DPI (`.png`) và file thông số (`.json`/`.txt`) thu được từ thực nghiệm đối chiếu `SigLIP-So400m-384` và `MedSigLIP-448` trên CIFAR-10 và NIH ChestX-ray14.

Mã băm kiểm chứng thứ tự chia tập Validation/Test NIH (`split_sha256`):
`56c694f8bd8df389e454ae66ed96d12e6f6ade96ce4d9b1477e64593da6a2a51` (0 bệnh nhân trùng nhau giữa Validation và Test).

## 1. Bảng số liệu (`tables/` hoặc `results_tables/`)

| Tên file | Nội dung |
| :--- | :--- |
| `nih_dataset_distribution.csv` | Số lượng và tỷ lệ 14 bệnh lý cùng `No Finding` trên tập Validation và Test |
| `text_weight_diff.csv` | Sai khác giữa 438 cặp tensor nhánh văn bản (`text_model.*`) của hai checkpoint |
| `cifar10_per_class.csv` | Độ chính xác Top-1 theo từng lớp trên CIFAR-10 và mức chênh lệch |
| `nih_main_results_prompt_v1.csv` | AUROC, ngưỡng `kappa_j`, `tau_j`, F1 từng bệnh lý trên NIH (`prompt_v1`) |
| `nih_prompt_sensitivity.csv` | So sánh AUROC giữa `prompt_v1` và `prompt_v2` cho cả hai mô hình |
| `nih_threshold_ablation.csv` | So sánh 3 chiến lược ngưỡng (`val_per_class`, `val_global_single`, `fixed_prob_0.5`) |
| `nih_qualitative_cases.csv` | 6 phim X-quang minh họa (nhãn thật, dự đoán của hai mô hình, nhóm lỗi) |
| `benchmark_cost.csv` | Thời gian tải, mã hóa prompt, độ trễ, thông lượng và Peak VRAM (`batch_size` 1, 8, 16, 32) |

## 2. Biểu đồ (`figures/` hoặc `results_figures/`)

| Tên file | Nội dung |
| :--- | :--- |
| `nih_label_distribution.png` | Phân bố nhãn NIH ChestX-ray14 trên Validation và Test |
| `cifar10_per_class_accuracy.png` | So sánh Top-1 Accuracy từng lớp trên CIFAR-10 |
| `cifar10_confusion_matrices.png` | Ma trận nhầm lẫn chuẩn hóa theo hàng của CIFAR-10 |
| `nih_auroc_comparison_v1.png` | So sánh AUROC 14 bệnh lý trên NIH (`prompt_v1`) |
| `nih_roc_curves.png` | Đường cong ROC của 4 bệnh lý tiêu biểu |
| `nih_prompt_sensitivity_delta_auroc.png` | Chênh lệch `ΔAUROC` giữa `prompt_v2` và `prompt_v1` |
| `nih_score_distributions_medsiglip.png` | Phân bố điểm đối sánh `P = σ(L)` của `MedSigLIP-448` kèm ngưỡng `τ_val` và `0,50` |
| `nih_qualitative_grid.png` | Lưới 6 phim X-quang gốc kèm nhãn thật và dự đoán của hai mô hình |
| `benchmark_inference_cost.png` | Độ trễ (ms/ảnh) và Peak VRAM (MB) theo kích thước lô trên `Tesla T4` |

## 3. Thông số cấu hình (`meta/` hoặc `metadata/`)

| Tên file | Nội dung |
| :--- | :--- |
| `checkpoint_inspection.json` | Đối chiếu cấu hình mạng, tokenizer, `(lambda, t, b)` và nhánh văn bản |
| `cifar10_metrics.json` | Tóm tắt Top-1 Accuracy trên tập kiểm thử CIFAR-10 |
| `nih_split_stats.json` | Thống kê chi tiết tập Validation và Test của NIH ChestX-ray14 |
| `nih_run_metadata.json` | Thông số hai lần trích xuất embedding NIH (`float32`, `batch_size=32`, thời gian chạy) |
| `benchmark_env.json` | Cấu hình GPU và tham số vòng lặp đo chi phí suy luận |
| `prompts.json` | Toàn bộ câu mô tả lớp cố định cho CIFAR-10 và NIH (`prompt_v1`, `prompt_v2`) |
| `split_sha256.txt` | Mã băm SHA-256 của danh sách ảnh Validation và Test |

## 4. Lưu ý kỹ thuật khi đọc số liệu

- `AUROC` được tính trực tiếp từ logit mà không dùng ngưỡng (zero-shot không ngưỡng). `Macro-F1` sử dụng ngưỡng riêng từng lớp `kappa_j` chọn trên tập Validation.
- Đại lượng `P = σ(L)` là điểm đối sánh, chưa hiệu chỉnh thành xác suất mắc bệnh. Với `MedSigLIP-448` (`t = 10,03`, `b = -10,0029`), logit trên NIH đều âm nên ngưỡng mặc định `τ = 0,5` cho Macro-F1 bằng `0`.
- Hai checkpoint khác nhau ở cả độ phân giải (`384` vs `448`), điểm khởi đầu và toàn bộ 438 tensor nhánh văn bản (cosine trung bình của `Z_T` là `0,2474`), nên chênh lệch kết quả chưa tách riêng được tác động của dữ liệu y khoa.
- Trong `nih_qualitative_grid.png` và `nih_qualitative_cases.csv`, giá trị `(0.00)` cạnh nhãn dự đoán của `MedSigLIP-448` là do làm tròn 2 chữ số thập phân; giá trị thực khoảng `1e-5` đến `2e-4` và vẫn vượt ngưỡng `τ_j` học trên Validation.
