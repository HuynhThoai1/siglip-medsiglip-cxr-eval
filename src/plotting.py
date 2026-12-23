"""Vẽ toàn bộ biểu đồ chuẩn báo cáo (300 DPI) với bảng màu đồng bộ Chương 2 và 3."""

from __future__ import annotations

from pathlib import Path
import textwrap
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # Backend không giao diện để chạy an toàn trên Kaggle & CLI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve

from .metrics import sigmoid_np

# Bảng màu khớp TikZ trong báo cáo LaTeX
COLOR_SIGLIP = "#1f5a99"      # Xanh dương đậm (SigLIP-So400m-384)
COLOR_MEDSIGLIP = "#0f8b8d"   # Xanh ngọc (MedSigLIP-448)
COLOR_ACCENT = "#d97706"      # Cam nhấn (chênh lệch / ngưỡng)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save_fig(fig: plt.Figure, out_path: Path, tight: bool = True) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_nih_label_distribution(stats_df: pd.DataFrame, out_path: Path) -> Path:
    """Biểu đồ phân bố tỷ lệ (%) 14 bệnh lý và No Finding trên Validation và Test."""
    df = stats_df.sort_values("test_pct", ascending=True)
    y = np.arange(len(df))
    h = 0.38

    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    ax.barh(y - h / 2, df["val_pct"], height=h, color=COLOR_SIGLIP, label="Validation")
    ax.barh(y + h / 2, df["test_pct"], height=h, color=COLOR_MEDSIGLIP, label="Test")
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("Tỷ lệ ảnh (%)")
    ax.set_title("Phân bố nhãn NIH ChestX-ray14 trên tập Validation và Test")
    ax.legend(frameon=False, loc="lower right")
    return _save_fig(fig, out_path)


def plot_cifar10_per_class(per_class_df: pd.DataFrame, out_path: Path) -> Path:
    """So sánh độ chính xác Top-1 từng lớp trên CIFAR-10 giữa 2 checkpoint."""
    x = np.arange(len(per_class_df))
    w = 0.38

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.bar(x - w / 2, per_class_df["siglip384_acc"] * 100.0, width=w, color=COLOR_SIGLIP, label="SigLIP-So400m-384")
    ax.bar(x + w / 2, per_class_df["medsiglip448_acc"] * 100.0, width=w, color=COLOR_MEDSIGLIP, label="MedSigLIP-448")
    ax.set_xticks(x)
    ax.set_xticklabels(per_class_df["class_name"], rotation=25, ha="right")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Độ chính xác phân loại zero-shot từng lớp trên CIFAR-10")
    ax.legend(frameon=False)
    return _save_fig(fig, out_path)


def plot_cifar10_confusion_matrices(
    cm_siglip: np.ndarray,
    cm_med: np.ndarray,
    class_names: List[str],
    out_path: Path,
) -> Path:
    """Vẽ cạnh nhau 2 ma trận nhầm lẫn chuẩn hóa theo hàng của CIFAR-10."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), constrained_layout=True)
    titles = ["SigLIP-So400m-384", "MedSigLIP-448"]
    for ax, cm, title in zip(axes, [cm_siglip, cm_med], titles):
        cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cm_norm, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thật")
        ax.set_title(title)
        ax.grid(False)
        for i in range(cm_norm.shape[0]):
            for j in range(cm_norm.shape[1]):
                val = cm_norm[i, j]
                if val >= 0.05:
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                            color="white" if val > 0.55 else "black", fontsize=6.5)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Tỷ lệ chuẩn hóa theo hàng")
    return _save_fig(fig, out_path, tight=False)


def plot_nih_auroc_comparison(main_df: pd.DataFrame, out_path: Path) -> Path:
    """Biểu đồ cột ngang so sánh AUROC 14 bệnh lý trên NIH ChestX-ray14 (Prompt Set 1)."""
    df = main_df.sort_values("medsiglip_auroc", ascending=True)
    y = np.arange(len(df))
    h = 0.38

    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    ax.barh(y - h / 2, df["siglip_auroc"], height=h, color=COLOR_SIGLIP, label="SigLIP-So400m-384")
    ax.barh(y + h / 2, df["medsiglip_auroc"], height=h, color=COLOR_MEDSIGLIP, label="MedSigLIP-448")

    sig_mean = float(df["siglip_auroc"].mean())
    med_mean = float(df["medsiglip_auroc"].mean())
    ax.axvline(sig_mean, color=COLOR_SIGLIP, linestyle="--", linewidth=1.2, alpha=0.8,
               label=f"Mean SigLIP ({sig_mean:.3f})")
    ax.axvline(med_mean, color=COLOR_MEDSIGLIP, linestyle="--", linewidth=1.2, alpha=0.8,
               label=f"Mean MedSigLIP ({med_mean:.3f})")

    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("AUROC (không ngưỡng)")
    ax.set_title("So sánh AUROC zero-shot từng bệnh lý trên NIH ChestX-ray14 (Prompt V1)")
    ax.legend(frameon=False, loc="lower right")
    return _save_fig(fig, out_path)


def plot_prompt_sensitivity(prompt_df: pd.DataFrame, out_path: Path) -> Path:
    """Biểu đồ chênh lệch Delta AUROC = (Prompt V2 - Prompt V1) của hai checkpoint."""
    df = prompt_df.sort_values("medsiglip_delta_auroc", ascending=True)
    y = np.arange(len(df))
    h = 0.38

    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    ax.barh(y - h / 2, df["siglip_delta_auroc"], height=h, color=COLOR_SIGLIP, label="SigLIP-So400m-384")
    ax.barh(y + h / 2, df["medsiglip_delta_auroc"], height=h, color=COLOR_MEDSIGLIP, label="MedSigLIP-448")
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("ΔAUROC (Prompt V2 − Prompt V1)")
    ax.set_title("Độ nhạy của AUROC với cách diễn đạt Prompt trên NIH ChestX-ray14")
    ax.legend(frameon=False)
    return _save_fig(fig, out_path)


def plot_roc_curves(
    y_true: np.ndarray,
    siglip_logits: np.ndarray,
    med_logits: np.ndarray,
    label_names: List[str],
    out_path: Path,
    selected_labels: List[str] | None = None,
) -> Path:
    """Vẽ đường cong ROC 2x2 cho các dấu hiệu bệnh lý tiêu biểu."""
    chosen = selected_labels or ["Cardiomegaly", "Effusion", "Pneumonia", "Nodule"]
    chosen = [lbl for lbl in chosen if lbl in label_names][:4]

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.2))
    for ax, lbl in zip(axes.ravel(), chosen):
        j = label_names.index(lbl)
        yt = y_true[:, j]
        if yt.sum() == 0 or yt.sum() == len(yt):
            ax.set_title(f"{lbl} (không đủ 2 lớp)")
            continue
        fpr_s, tpr_s, _ = roc_curve(yt, siglip_logits[:, j])
        fpr_m, tpr_m, _ = roc_curve(yt, med_logits[:, j])
        ax.plot(fpr_s, tpr_s, color=COLOR_SIGLIP, lw=1.8, label=f"SigLIP ({auc(fpr_s, tpr_s):.3f})")
        ax.plot(fpr_m, tpr_m, color=COLOR_MEDSIGLIP, lw=1.8, label=f"MedSigLIP ({auc(fpr_m, tpr_m):.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6)
        ax.set_title(lbl)
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.legend(frameon=False, loc="lower right")
    return _save_fig(fig, out_path)


def plot_score_distributions(
    y_true: np.ndarray,
    med_probs: np.ndarray,
    kappa_med: np.ndarray,
    label_names: List[str],
    out_path: Path,
    selected_labels: List[str] | None = None,
) -> Path:
    """Histogram phân bố điểm Sigmoid P_ij (dương vs âm) cùng ngưỡng Val tau_j và 0.5."""
    chosen = selected_labels or ["Cardiomegaly", "Effusion", "Pneumonia", "Nodule"]
    chosen = [lbl for lbl in chosen if lbl in label_names][:4]

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.6))
    for ax, lbl in zip(axes.ravel(), chosen):
        j = label_names.index(lbl)
        pos_scores = med_probs[y_true[:, j] == 1, j]
        neg_scores = med_probs[y_true[:, j] == 0, j]
        tau_j = float(sigmoid_np(kappa_med[j]))

        bins = np.linspace(0, 1, 35)
        if len(neg_scores) > 0:
            ax.hist(neg_scores, bins=bins, density=True, alpha=0.45, color=COLOR_SIGLIP, label="Âm tính (Y=0)")
        if len(pos_scores) > 0:
            ax.hist(pos_scores, bins=bins, density=True, alpha=0.55, color=COLOR_MEDSIGLIP, label="Dương tính (Y=1)")
        ax.axvline(tau_j, color=COLOR_ACCENT, lw=1.8, linestyle="-", label=f"τ_val = {tau_j:.2f}")
        ax.axvline(0.5, color="black", lw=1.2, linestyle="--", label="τ = 0.50")
        ax.set_title(lbl)
        ax.set_xlabel("Điểm đối sánh P = σ(L)")
        ax.set_ylabel("Mật độ")
        ax.legend(frameon=False, fontsize=8)
    return _save_fig(fig, out_path)


def plot_benchmark_cost(bench_df: pd.DataFrame, out_path: Path) -> Path:
    """Biểu đồ Latency (ms/ảnh) và Peak VRAM (MB) theo kích thước lô."""
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    for model_key, label, color in [
        ("siglip384", "SigLIP-So400m-384 (729 ô)", COLOR_SIGLIP),
        ("medsiglip448", "MedSigLIP-448 (1024 ô)", COLOR_MEDSIGLIP),
    ]:
        sub = bench_df[bench_df["model_key"] == model_key].sort_values("batch_size")
        if sub.empty:
            continue
        axes[0].plot(sub["batch_size"], sub["latency_ms_per_image"], marker="o", color=color, lw=2, label=label)
        axes[1].plot(sub["batch_size"], sub["peak_vram_allocated_mb"], marker="s", color=color, lw=2, label=label)

    axes[0].set_title("Độ trễ suy luận trên mỗi ảnh")
    axes[0].set_xlabel("Kích thước lô (batch size)")
    axes[0].set_ylabel("Latency (ms / ảnh)")
    axes[0].legend(frameon=False, fontsize=8.5)

    axes[1].set_title("Bộ nhớ GPU cực đại (Peak VRAM)")
    axes[1].set_xlabel("Kích thước lô (batch size)")
    axes[1].set_ylabel("VRAM đã cấp phát (MB)")
    axes[1].legend(frameon=False, fontsize=8.5)
    return _save_fig(fig, out_path)


def plot_qualitative_grid(
    cases_df: pd.DataFrame,
    image_path_map: Dict[str, Path],
    out_path: Path,
) -> Path | None:
    """Vẽ lưới 2x3 ảnh X-quang phân tích định tính nếu tìm thấy file ảnh gốc NIH."""
    if cases_df.empty:
        return None
    from PIL import Image

    n = min(6, len(cases_df))
    rows = 2 if n > 3 else 1
    cols = 3
    fig, axes = plt.subplots(rows, cols, figsize=(13.2, 5.4 * rows))
    axes_list = np.atleast_1d(axes).ravel()

    plotted = 0
    for i in range(n):
        row = cases_df.iloc[i]
        img_name = str(row["image_index"])
        ax = axes_list[i]
        if img_name not in image_path_map:
            ax.text(0.5, 0.5, f"Thiếu ảnh:\n{img_name}", ha="center", va="center")
            ax.axis("off")
            continue
        with Image.open(image_path_map[img_name]) as im:
            ax.imshow(im.convert("L"), cmap="gray")
        gt_wrapped = textwrap.fill(f"GT: {row['ground_truth']}", width=40)
        sig_wrapped = textwrap.fill(f"SigLIP: {row['siglip384_pred']}", width=44)
        med_wrapped = textwrap.fill(f"MedSigLIP: {row['medsiglip448_pred']}", width=44)
        ax.set_title(
            f"{row['case_category']}\n{img_name}\n{gt_wrapped}",
            fontsize=8.2,
            pad=6,
        )
        ax.set_xlabel(
            f"{sig_wrapped}\n{med_wrapped}",
            fontsize=7.2,
            labelpad=5,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        plotted += 1

    for j in range(n, len(axes_list)):
        axes_list[j].axis("off")

    if plotted == 0:
        plt.close(fig)
        return None
    fig.subplots_adjust(hspace=0.45, wspace=0.14)
    return _save_fig(fig, out_path, tight=False)
