# Danh sách đường dẫn mã nguồn, mô hình, dữ liệu và tài liệu tham khảo

## 1. Mã nguồn đồ án

- GitHub Repository: https://github.com/HuynhThoai1/siglip-medsiglip-cxr-eval

## 2. Checkpoint mô hình và mã nguồn tham chiếu

- SigLIP-So400m/14 (384×384): https://huggingface.co/google/siglip-so400m-patch14-384
- MedSigLIP (448×448, yêu cầu chấp nhận điều khoản *Health AI Developer Foundations*): https://huggingface.co/google/medsiglip-448
- Cài đặt tham chiếu `modeling_siglip.py` (Hugging Face Transformers v4.52.4): https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/models/siglip/modeling_siglip.py

## 3. Tập dữ liệu

- CIFAR-10 (Krizhevsky, 2009): https://www.cs.toronto.edu/~kriz/cifar.html
- NIH ChestX-ray14 (Wang et al., 2017 — bản Kaggle): https://www.kaggle.com/datasets/nih-chest-xrays/data

## 4. Bài báo và tài liệu kỹ thuật chính

- Zhai et al. (ICCV 2023), *Sigmoid Loss for Language Image Pre-Training*: https://arxiv.org/abs/2303.15343
- Tschannen et al. (2025), *SigLIP 2*: https://arxiv.org/abs/2502.14786
- Sellergren et al. (2025), *MedGemma Technical Report*: https://arxiv.org/abs/2507.05201v3
- Google Health AI Developer Foundations, *MedSigLIP Model Card*: https://developers.google.com/health-ai-developer-foundations/medsiglip/model-card
- Radford et al. (ICML 2021), *CLIP*: https://proceedings.mlr.press/v139/radford21a.html
- Wang et al. (CVPR 2017), *ChestX-ray8 / NIH ChestX-ray14*: https://openaccess.thecvf.com/content_cvpr_2017/html/Wang_ChestX-ray8_Hospital-Scale_Chest_CVPR_2017_paper.html
