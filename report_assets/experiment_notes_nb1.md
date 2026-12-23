# Ghi chú kết quả Notebook #1 (tạm thời trước khi gộp NB #5)

- **split_sha256:** `56c694f8bd8df389e454ae66ed96d12e6f6ade96ce4d9b1477e64593da6a2a51`
- **Tiền xử lý thống nhất:** resize `BILINEAR`, chuẩn hóa `[-1, 1]`, pad văn bản `64` token
- **Môi trường:** GPU `Tesla T4` (`14.56` GB VRAM), Python `3.13.16`, PyTorch `2.11.0+cu130`, transformers `5.20.2`, CUDA `13.0`
- **Tập Validation NIH:** `13025` ảnh, `4201` bệnh nhân (`No Finding`: `7362`)
- **Tập Test NIH:** `25596` ảnh, `2797` bệnh nhân (`No Finding`: `9861`)

## 1. Kiểm chứng nhánh văn bản (Mục 3.5.5 & 4.3)
- Tokenizer giống hệt trên 14 prompt: `True`
- Tất cả tensor nhánh văn bản giống hệt: `False` (0/438 tensor)
- Cosine trung bình giữa hai bộ Z_T: `0.2474`
- SigLIP-So400m-384: `lambda=4.7215`, `t=112.33`, `b=-16.5464`
- MedSigLIP-448: `lambda=2.3055`, `t=10.03`, `b=-10.0029`

## 2. Kết quả phân loại đơn nhãn CIFAR-10 (Mục 4.4)
- Số mẫu kiểm thử: `10000`
- SigLIP-So400m-384 Top-1 Accuracy: **95.05%**
- MedSigLIP-448 Top-1 Accuracy: **88.46%**
- Chênh lệch (Med - SigLIP): **-6.59 điểm %**

## 3. Lưu ý
- Chưa có kết quả NB #2, #3 (NIH ChestX-ray14) và NB #4 (benchmark GPU).
- Khi đủ 4 notebook, chạy `05_kaggle_analyze_and_export.ipynb` để xuất trọn bộ `report_assets/`.
