# Tóm tắt kết quả thực nghiệm

- **Mã băm chia tập (`split_sha256`):** `56c694f8bd8df389e454ae66ed96d12e6f6ade96ce4d9b1477e64593da6a2a51` (0 bệnh nhân trùng Val/Test)
- **Tiền xử lý thống nhất:** resize `BILINEAR`, chuẩn hóa `[-1, 1]`, đệm văn bản `64` token
- **Độ chính xác chạy GPU:** `float32` (`use_amp_fp16=False`), `batch_size=32`
- **Tập Validation NIH:** `13025` ảnh, `4201` bệnh nhân (`No Finding`: `7362`)
- **Tập Test NIH:** `25596` ảnh, `2797` bệnh nhân (`No Finding`: `9861`)

## 1. Kiểm chứng nhánh văn bản

- Tokenizer giống hệt trên 14 prompt: `True`
- Tất cả tensor nhánh văn bản giống hệt: `False` (`0/438` tensor)
- Cosine trung bình giữa vector `Z_T` của hai mô hình: `0.2474`
- `SigLIP-So400m-384`: `lambda=4.7215`, `t=112.33`, `b=-16.5464`
- `MedSigLIP-448`: `lambda=2.3055`, `t=10.03`, `b=-10.0029`

## 2. Phân loại đơn nhãn CIFAR-10

- `SigLIP-So400m-384` Top-1 Accuracy: **95.05%**
- `MedSigLIP-448` Top-1 Accuracy: **88.46%**
- Chênh lệch (`MedSigLIP − SigLIP`): **-6.59 điểm %**

## 3. Phân loại đa nhãn NIH ChestX-ray14

- **Prompt V1 — Mean AUROC (không ngưỡng):** `SigLIP-So400m-384` = **0.5906**, `MedSigLIP-448` = **0.7031** (`Δ = +0.1126`)
- **Prompt V1 — Macro-F1 (ngưỡng `kappa_j` chọn trên Val):** `SigLIP-So400m-384` = **0.1515**, `MedSigLIP-448` = **0.2277** (`Δ = +0.0762`)
- **Prompt V2 — Mean AUROC:** `SigLIP-So400m-384` = `0.5936`, `MedSigLIP-448` = `0.7003`
- **Prompt V2 — Macro-F1:** `SigLIP-So400m-384` = `0.1590`, `MedSigLIP-448` = `0.2162`

## 4. Chi phí suy luận (cùng GPU)

- GPU benchmark: `Tesla T4` (`14.56 GB` VRAM)
- Batch `1`: Latency `233.82` vs `360.69` ms/ảnh (`1.54x`) | VRAM `3398` vs `3416` MB
- Batch `8`: Latency `244.19` vs `357.62` ms/ảnh (`1.46x`) | VRAM `3669` vs `3792` MB
- Batch `16`: Latency `261.35` vs `355.58` ms/ảnh (`1.36x`) | VRAM `3979` vs `4225` MB
- Batch `32`: Latency `252.33` vs `344.74` ms/ảnh (`1.37x`) | VRAM `4591` vs `5087` MB

## 5. Giới hạn diễn giải

- `AUROC` là chỉ số không ngưỡng; `Macro-F1` phụ thuộc ngưỡng chọn trên tập Validation.
- Hai checkpoint khác nhau về độ phân giải (`384` vs `448`), điểm khởi đầu và trọng số nhánh văn bản, nên chưa tách riêng được đóng góp của dữ liệu y khoa.
- Điểm đối sánh `P = σ(L)` chưa được hiệu chỉnh thành xác suất lâm sàng.
