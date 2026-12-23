# Gói dữ liệu viết báo cáo Chương 4 và Chương 5

Thư mục này chứa toàn bộ bảng số liệu (`.csv`), biểu đồ 300 DPI (`.png`), file thông số (`.json`/`.txt`) và tóm tắt tự động (`experiment_notes.md`) xuất từ bước tổng hợp NB #5 trên đủ 4 lần chạy Kaggle (`split_sha256` đã xác minh khớp tuyệt đối: `56c694f8bd8df389e454ae66ed96d12e6f6ade96ce4d9b1477e64593da6a2a51`).

Hai thành viên chỉ cần mở thư mục này trên GitHub để xem số liệu, không cần tải file `.npy` hay chạy lại notebook. Cả 9 biểu đồ PNG đã được tải sẵn lên thư mục `images/exp/` trên Murfy, hai bạn chèn trực tiếp bằng `\includegraphics[width=...]{images/exp/<ten-file>.png}`.

## 1. Bảng tra cứu file theo phân công

### Lý Thái Thuận (Mục 4.1, 4.2, 4.3, 4.4, 4.6, 5.1)

| Mục báo cáo | File cần dùng |
| :--- | :--- |
| **4.1** Mục đích thử nghiệm | `experiment_notes.md` |
| **4.2.1** Môi trường phần cứng, phần mềm | `meta/checkpoint_inspection.json`, `meta/benchmark_env.json`, `meta/nih_run_metadata.json`, `meta/split_sha256.txt` |
| **4.2.2** Dữ liệu và chia tập NIH | `tables/nih_dataset_distribution.csv`, `images/exp/nih_label_distribution.png` (`figures/` trên GitHub), `meta/nih_split_stats.json` |
| **4.2.3** Bộ câu mô tả lớp (Prompt) | `meta/prompts.json` |
| **4.3** Kiểm chứng nhánh văn bản và `lambda, t, b` | `tables/text_weight_diff.csv`, `meta/checkpoint_inspection.json`, `experiment_notes.md` (Mục 1) |
| **4.4** Kết quả đơn nhãn CIFAR-10 | `tables/cifar10_per_class.csv`, `images/exp/cifar10_per_class_accuracy.png`, `images/exp/cifar10_confusion_matrices.png`, `meta/cifar10_metrics.json` |
| **4.6** Chi phí suy luận | `tables/benchmark_cost.csv`, `images/exp/benchmark_inference_cost.png`, `meta/benchmark_env.json` |
| **5.1** Kết luận theo RQ1–RQ4 | `experiment_notes.md` (lấy thêm Mean AUROC và Macro-F1 từ Đặng Nhật Trường) |

### Đặng Nhật Trường (Mục 4.5, 4.7, 5.2, 5.3)

| Mục báo cáo | File cần dùng |
| :--- | :--- |
| **4.5.1** NIH kết quả chính (`prompt_v1`) | `tables/nih_main_results_prompt_v1.csv`, `images/exp/nih_auroc_comparison_v1.png`, `images/exp/nih_roc_curves.png` |
| **4.5.2** Độ nhạy prompt (`prompt_v1` vs `prompt_v2`) | `tables/nih_prompt_sensitivity.csv`, `images/exp/nih_prompt_sensitivity_delta_auroc.png` |
| **4.5.3** Ablation ngưỡng và phân bố điểm `P_ij` | `tables/nih_threshold_ablation.csv`, `images/exp/nih_score_distributions_medsiglip.png` |
| **4.7.1** Phân tích lỗi trên 6 ca X-quang | `tables/nih_qualitative_cases.csv`, `images/exp/nih_qualitative_grid.png` |
| **4.7.2** Bàn luận tổng hợp và giới hạn | `experiment_notes.md` (Mục 3, 5) và kết quả Mục 4.3 của Lý Thái Thuận |
| **5.2 & 5.3** Hạn chế và hướng phát triển | `experiment_notes.md` |

## 2. Quy ước khi chèn số liệu vào LaTeX trên Murfy

- Dùng dấu phẩy thập phân trong báo cáo tiếng Việt (ví dụ: `0{,}7031`, `95{,}05\%`).
- Tên chuẩn hai mô hình: `SigLIP-So400m-384` và `MedSigLIP-448`.
- Gọi `P = sigma(L)` là **điểm đối sánh**, không gọi là xác suất mắc bệnh. Lưu ý từ `tables/nih_threshold_ablation.csv`: `MedSigLIP-448` đạt Macro-F1 bằng `0` ở ngưỡng mặc định `tau = 0,5` vì mọi logit đều âm (từ `-11,05` đến `-8,47` do `b = -10,0029`, `t = 10,03`).
- Ghi rõ **AUROC** là zero-shot không dùng nhãn/ngưỡng, còn **Macro-F1** là zero-shot có ngưỡng chọn trên tập Validation.
- Không quy toàn bộ chênh lệch cho dữ liệu y khoa vì hai checkpoint khác nhau ở cả độ phân giải (`384` vs `448`), điểm khởi đầu và toàn bộ 438 tensor nhánh văn bản (`cosine` trung bình của `Z_T` chỉ là `0,2474`).
- Trên hình `nih_qualitative_grid.png`, con số `(0.00)` cạnh nhãn dự đoán của `MedSigLIP-448` là do làm tròn 2 chữ số thập phân (giá trị `P_ij` thực khoảng `1e-5` đến `2e-4` nhưng vẫn vượt ngưỡng `tau_j` học trên Validation).
- Sau khi viết xong từng mục trên Murfy, xóa dòng giữ chỗ màu xám `\textcolor{gray}{\textit{[...]}}`.
