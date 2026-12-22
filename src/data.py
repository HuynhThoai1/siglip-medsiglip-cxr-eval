"""Xử lý dữ liệu, tiền xử lý ảnh thống nhất và chia tập NIH tất định theo bệnh nhân.

Điểm quan trọng:
- Hàm build_nih_splits(...) luôn sắp xếp Patient ID tăng dần trước khi xáo trộn bằng seed cố định,
  nên Kaggle #1, #2, #3 đều tạo ra đúng 100% cùng tập Val và Test (kiểm chứng qua split_sha256).
- Cả hai mô hình dùng duy nhất một phép resize BILINEAR và chuẩn hóa điểm ảnh về [-1, 1]
  đúng theo Mục 3.6.2 của báo cáo.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from .config import (
    IMAGE_MEAN,
    IMAGE_STD,
    NIH_PATHOLOGIES,
    NIH_VAL_PATIENT_RATIO,
    SEED,
)


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho Python, NumPy và PyTorch để đảm bảo khả năng tái lập."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_image_transform(image_size: int) -> transforms.Compose:
    """Pipeline tiền xử lý ảnh thống nhất cho SigLIP-384 và MedSigLIP-448.

    Các bước (Mục 3.6.2):
    1. Đổi kích thước bằng nội suy song tuyến tính (BILINEAR) duy nhất.
    2. Đưa giá trị điểm ảnh từ [0, 255] về [0, 1] qua ToTensor().
    3. Chuẩn hóa (x - 0.5) / 0.5 về khoảng [-1, 1].
    """
    return transforms.Compose([
        transforms.Resize(
            (image_size, image_size),
            interpolation=Image.Resampling.BILINEAR,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])


def index_nih_image_paths(data_dir: Path) -> Dict[str, Path]:
    """Lập chỉ mục nhanh toàn bộ file ảnh .png trong cấu trúc thư mục NIH trên Kaggle.

    Trên Kaggle, dataset nih-chest-xrays/data chia ảnh vào images_001/images .. images_012/images.
    Hàm cũng hỗ trợ trường hợp tất cả ảnh nằm gọn trong data_dir/images/ hoặc thư mục con bất kỳ.
    """
    data_dir = Path(data_dir)
    path_map: Dict[str, Path] = {}

    # Ưu tiên quét nhanh các thư mục chuẩn images_*/images và images/
    search_dirs: List[Path] = []
    for entry in sorted(data_dir.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name == "images":
            search_dirs.append(entry)
        elif entry.name.startswith("images_") and (entry / "images").is_dir():
            search_dirs.append(entry / "images")

    if search_dirs:
        for folder in search_dirs:
            with os.scandir(folder) as it:
                for file_entry in it:
                    if file_entry.is_file() and file_entry.name.lower().endswith(".png"):
                        path_map[file_entry.name] = Path(file_entry.path)
    else:
        for img_path in data_dir.rglob("*.png"):
            path_map[img_path.name] = img_path

    if not path_map:
        raise FileNotFoundError(f"Không tìm thấy file .png nào trong {data_dir}")
    return path_map


def encode_nih_labels(finding_labels_series: pd.Series) -> np.ndarray:
    """Chuyển cột 'Finding Labels' thành ma trận nhị phân (N, 14).

    Hàng 'No Finding' sẽ có toàn bộ 14 phần tử bằng 0 (Bảng 3.3, Chương 3).
    """
    label_to_idx = {name: i for i, name in enumerate(NIH_PATHOLOGIES)}
    y = np.zeros((len(finding_labels_series), len(NIH_PATHOLOGIES)), dtype=np.int64)
    for row_idx, raw_labels in enumerate(finding_labels_series.astype(str)):
        for token in raw_labels.split("|"):
            token = token.strip()
            if token in label_to_idx:
                y[row_idx, label_to_idx[token]] = 1
    return y


def compute_split_sha256(val_names: List[str], test_names: List[str]) -> str:
    """Tính mã băm SHA-256 trên thứ tự tên ảnh Val và Test để kiểm tra chéo giữa các máy Kaggle."""
    hasher = hashlib.sha256()
    hasher.update("VAL\n".encode("utf-8"))
    for name in val_names:
        hasher.update(f"{name}\n".encode("utf-8"))
    hasher.update("TEST\n".encode("utf-8"))
    for name in test_names:
        hasher.update(f"{name}\n".encode("utf-8"))
    return hasher.hexdigest()


def _summarize_split(df: pd.DataFrame, y: np.ndarray) -> Dict:
    """Tổng hợp thống kê số ảnh, bệnh nhân, tần suất 14 nhãn và số nhãn đồng xuất hiện."""
    num_labels_per_img = y.sum(axis=1)
    class_counts = {
        label: int(y[:, idx].sum()) for idx, label in enumerate(NIH_PATHOLOGIES)
    }
    class_prevalence = {
        label: float(y[:, idx].mean()) if len(y) > 0 else 0.0
        for idx, label in enumerate(NIH_PATHOLOGIES)
    }
    return {
        "num_images": int(len(df)),
        "num_patients": int(df["Patient ID"].nunique()),
        "no_finding_count": int((num_labels_per_img == 0).sum()),
        "single_pathology_count": int((num_labels_per_img == 1).sum()),
        "multi_pathology_count": int((num_labels_per_img >= 2).sum()),
        "avg_pathologies_per_image": float(num_labels_per_img.mean()) if len(y) > 0 else 0.0,
        "class_counts": class_counts,
        "class_prevalence": class_prevalence,
    }


def _read_name_list(path: Path) -> List[str]:
    """Đọc danh sách tên file từ train_val_list.txt hoặc test_list.txt."""
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def build_nih_splits(
    data_dir: Path,
    val_patient_ratio: float = NIH_VAL_PATIENT_RATIO,
    seed: int = SEED,
    save_processed_dir: Path | None = None,
) -> Dict:
    """Chia tập Validation và Test của NIH ChestX-ray14 theo Patient ID (không rò rỉ bệnh nhân).

    - Tập Test giữ nguyên danh sách công khai `test_list.txt`.
    - Tập Validation tách ngẫu nhiên tất định `val_patient_ratio` số bệnh nhân từ `train_val_list.txt`.
    """
    data_dir = Path(data_dir)
    entry_csv = data_dir / "Data_Entry_2017.csv"
    train_val_file = data_dir / "train_val_list.txt"
    test_file = data_dir / "test_list.txt"

    meta_df = pd.read_csv(
        entry_csv,
        usecols=["Image Index", "Finding Labels", "Patient ID"],
    )
    meta_df["Image Index"] = meta_df["Image Index"].astype(str).str.strip()
    meta_df["Patient ID"] = meta_df["Patient ID"].astype(int)
    meta_by_name = meta_df.set_index("Image Index")

    train_val_names = _read_name_list(train_val_file)
    test_names = _read_name_list(test_file)

    # Giữ nguyên thứ tự công khai của test_list.txt và train_val_list.txt
    train_val_df = meta_by_name.loc[train_val_names].reset_index()
    test_df = meta_by_name.loc[test_names].reset_index()

    # Tách theo Patient ID đã sắp xếp tăng dần để đảm bảo tất định trên mọi OS/máy
    tv_patients = np.array(sorted(train_val_df["Patient ID"].unique()))
    test_patients = set(test_df["Patient ID"].unique())

    rng = np.random.default_rng(seed)
    shuffled_patients = rng.permutation(tv_patients)
    n_val_patients = max(1, int(round(len(tv_patients) * val_patient_ratio)))
    val_patient_set = set(shuffled_patients[:n_val_patients].tolist())

    # Kiểm tra cứng: không được phép trùng bệnh nhân giữa Val và Test
    if val_patient_set & test_patients:
        raise AssertionError("Phát hiện rò rỉ bệnh nhân giữa tập Validation và tập Test!")

    val_df = (
        train_val_df[train_val_df["Patient ID"].isin(val_patient_set)]
        .sort_values("Image Index")
        .reset_index(drop=True)
    )
    test_df = test_df.reset_index(drop=True)

    # Lưu kèm vector nhãn nhị phân 14 chiều
    val_y = encode_nih_labels(val_df["Finding Labels"])
    test_y = encode_nih_labels(test_df["Finding Labels"])

    split_sha256 = compute_split_sha256(
        val_df["Image Index"].tolist(),
        test_df["Image Index"].tolist(),
    )

    stats = {
        "seed": seed,
        "val_patient_ratio": val_patient_ratio,
        "split_sha256": split_sha256,
        "train_val_total_images": int(len(train_val_df)),
        "train_val_total_patients": int(len(tv_patients)),
        "patient_overlap_val_test": int(len(val_patient_set & test_patients)),
        "val": _summarize_split(val_df, val_y),
        "test": _summarize_split(test_df, test_y),
    }

    if save_processed_dir is not None:
        out_dir = Path(save_processed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        val_df.to_csv(out_dir / "nih_val_split.csv", index=False, encoding="utf-8")
        test_df.to_csv(out_dir / "nih_test_split.csv", index=False, encoding="utf-8")
        with (out_dir / "nih_split_stats.json").open("w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        (out_dir / "split_sha256.txt").write_text(split_sha256 + "\n", encoding="utf-8")

    return {
        "val_df": val_df,
        "test_df": test_df,
        "val_y": val_y,
        "test_y": test_y,
        "stats": stats,
        "split_sha256": split_sha256,
    }


def build_nih_stats_dataframe(split_stats: Dict) -> pd.DataFrame:
    """Chuyển dict thống kê Val/Test thành DataFrame gọn để lưu CSV và vẽ biểu đồ."""
    rows = []
    for label in NIH_PATHOLOGIES:
        val_c = split_stats["val"]["class_counts"][label]
        val_p = split_stats["val"]["class_prevalence"][label]
        test_c = split_stats["test"]["class_counts"][label]
        test_p = split_stats["test"]["class_prevalence"][label]
        rows.append({
            "label": label,
            "val_count": val_c,
            "val_pct": val_p * 100.0,
            "test_count": test_c,
            "test_pct": test_p * 100.0,
        })
    rows.append({
        "label": "No Finding",
        "val_count": split_stats["val"]["no_finding_count"],
        "val_pct": split_stats["val"]["no_finding_count"] / max(1, split_stats["val"]["num_images"]) * 100.0,
        "test_count": split_stats["test"]["no_finding_count"],
        "test_pct": split_stats["test"]["no_finding_count"] / max(1, split_stats["test"]["num_images"]) * 100.0,
    })
    return pd.DataFrame(rows)


class NIHImageDataset(Dataset):
    """PyTorch Dataset đọc ảnh X-quang NIH ChestX-ray14 và ép 3 kênh RGB."""

    def __init__(
        self,
        image_names: List[str],
        image_path_map: Dict[str, Path],
        image_size: int,
    ) -> None:
        self.image_names = list(image_names)
        self.image_path_map = image_path_map
        self.transform = build_image_transform(image_size)

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        name = self.image_names[idx]
        img_path = self.image_path_map[name]
        # Ép convert("RGB") để xử lý an toàn cả ảnh xám 1 kênh lẫn ảnh RGBA 4 kênh
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            tensor = self.transform(rgb_img)
        return tensor, idx


def load_cifar10_test_dataset(raw_dir: Path, image_size: int) -> datasets.CIFAR10:
    """Tải và chuẩn hóa tập kiểm thử CIFAR-10 (10.000 ảnh) theo đúng pipeline thống nhất."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    tf = transforms.Compose([
        transforms.Lambda(lambda im: im.convert("RGB")),
        build_image_transform(image_size),
    ])
    return datasets.CIFAR10(root=str(raw_dir), train=False, download=True, transform=tf)
