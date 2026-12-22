"""Cấu hình trung tâm (Single Source of Truth) cho toàn bộ thực nghiệm.

Mọi hằng số, checkpoint, quy tắc tiền xử lý và hai bộ prompt cố định được khóa tại đây
để đảm bảo 4 máy Kaggle chạy song song luôn cho kết quả đồng nhất và khớp Chương 3.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# 1. Đường dẫn chuẩn của dự án
# ---------------------------------------------------------------------------
CODE_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = CODE_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = CODE_ROOT / "data" / "processed"
OUTPUTS_DIR: Path = CODE_ROOT / "outputs"
REPORT_ASSETS_DIR: Path = CODE_ROOT / "report_assets"

# ---------------------------------------------------------------------------
# 2. Hằng số tái lập và tiền xử lý thống nhất (Mục 3.6.2 - 3.6.3)
# ---------------------------------------------------------------------------
SEED: int = 42
TEXT_MAX_LENGTH: int = 64        # Bắt buộc: SigLIP lấy trạng thái ở vị trí token thứ 64
RESIZE_METHOD: str = "BILINEAR"  # Một phương pháp nội suy duy nhất cho cả hai checkpoint
IMAGE_MEAN: tuple[float, float, float] = (0.5, 0.5, 0.5)
IMAGE_STD: tuple[float, float, float] = (0.5, 0.5, 0.5)

# Tỷ lệ bệnh nhân tách từ train_val_list.txt làm tập Validation (0 trùng Test)
NIH_VAL_PATIENT_RATIO: float = 0.15

# Mặc định dùng float32 gốc ("origin") cho kết quả chính xác và ổn định nhất.
# Đổi thành True nếu muốn tăng tốc bằng mixed precision (autocast fp16) trên GPU T4.
USE_AMP_FP16: bool = False


# ---------------------------------------------------------------------------
# 3. Thông số hai checkpoint đối chiếu (Bảng 3.1, Chương 3)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """Thông tin cấu hình cố định của một checkpoint."""

    key: str
    display_name: str
    model_id: str
    image_size: int
    patch_size: int
    num_patches: int


MODEL_SPECS: Dict[str, ModelSpec] = {
    "siglip384": ModelSpec(
        key="siglip384",
        display_name="SigLIP-So400m-384",
        model_id="google/siglip-so400m-patch14-384",
        image_size=384,
        patch_size=14,
        num_patches=27 * 27,  # floor(384 / 14)^2 = 729 ô ảnh
    ),
    "medsiglip448": ModelSpec(
        key="medsiglip448",
        display_name="MedSigLIP-448",
        model_id="google/medsiglip-448",
        image_size=448,
        patch_size=14,
        num_patches=32 * 32,  # (448 / 14)^2 = 1024 ô ảnh
    ),
}

# ---------------------------------------------------------------------------
# 4. Nhãn và bộ Prompt cố định (chốt trước khi chạy trên tập kiểm thử)
# ---------------------------------------------------------------------------
CIFAR10_CLASSES: List[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def build_cifar10_prompts() -> List[str]:
    """Tạo 10 câu mô tả cho CIFAR-10 theo mẫu cố định của Mục 3.6.3."""
    return [f"a photo of a {cls_name}" for cls_name in CIFAR10_CLASSES]


# Thứ tự 14 bệnh lý chuẩn của bộ dữ liệu NIH ChestX-ray14
NIH_PATHOLOGIES: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]

# Bộ Prompt chính (prompt_v1): "a chest X-ray showing {pathology}"
NIH_PROMPTS_V1: Dict[str, str] = {
    label: f"a chest X-ray showing {label.replace('_', ' ').lower()}"
    for label in NIH_PATHOLOGIES
}

# Bộ Prompt phụ (prompt_v2): cách diễn đạt lâm sàng đầy đủ hơn
_NIH_CLINICAL_TERMS_V2: Dict[str, str] = {
    "Atelectasis": "pulmonary atelectasis",
    "Cardiomegaly": "cardiomegaly and enlarged cardiac silhouette",
    "Effusion": "pleural effusion",
    "Infiltration": "pulmonary infiltration",
    "Mass": "lung mass",
    "Nodule": "pulmonary nodule",
    "Pneumonia": "pneumonia",
    "Pneumothorax": "pneumothorax",
    "Consolidation": "lung consolidation",
    "Edema": "pulmonary edema",
    "Emphysema": "pulmonary emphysema",
    "Fibrosis": "pulmonary fibrosis",
    "Pleural_Thickening": "pleural thickening",
    "Hernia": "hiatal hernia",
}

NIH_PROMPTS_V2: Dict[str, str] = {
    label: f"frontal chest radiograph with findings of {_NIH_CLINICAL_TERMS_V2[label]}"
    for label in NIH_PATHOLOGIES
}


def get_nih_prompts(version: str) -> List[str]:
    """Trả về danh sách 14 câu prompt theo đúng thứ tự NIH_PATHOLOGIES."""
    if version == "prompt_v1":
        mapping = NIH_PROMPTS_V1
    elif version == "prompt_v2":
        mapping = NIH_PROMPTS_V2
    else:
        raise ValueError(f"Bộ prompt không hợp lệ: {version!r}. Chọn 'prompt_v1' hoặc 'prompt_v2'.")
    return [mapping[label] for label in NIH_PATHOLOGIES]


def save_prompts_json(path: Path) -> Path:
    """Lưu toàn bộ bộ prompt cố định ra file JSON để lưu vết và tái lập."""
    payload = {
        "text_max_length": TEXT_MAX_LENGTH,
        "cifar10": {
            "template": "a photo of a {class}",
            "classes": CIFAR10_CLASSES,
            "prompts": build_cifar10_prompts(),
        },
        "nih_pathologies": NIH_PATHOLOGIES,
        "nih_prompt_v1": NIH_PROMPTS_V1,
        "nih_prompt_v2": NIH_PROMPTS_V2,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def resolve_nih_data_dir(user_dir: str | Path | None = None) -> Path:
    """Tự động tìm thư mục gốc của NIH ChestX-ray14 trên Kaggle hoặc local."""
    candidates: List[Path] = []
    if user_dir:
        candidates.append(Path(user_dir))
    candidates.extend([
        Path("/kaggle/input/data"),
        Path("/kaggle/input/datasets/nih-chest-xrays/data"),
        Path("/kaggle/input/nih-chest-xrays-data"),
        DATA_RAW_DIR / "nih",
    ])
    for cand in candidates:
        if (cand / "Data_Entry_2017.csv").is_file():
            return cand
    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Không tìm thấy Data_Entry_2017.csv trong các đường dẫn:\n  - "
        + searched
        + "\nHãy truyền tường minh --nih_data_dir."
    )
