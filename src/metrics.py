"""Các độ đo đánh giá, chọn ngưỡng trên tập kiểm định và lọc ca phân tích lỗi.

Bám sát Chương 3:
- Đơn nhãn (CIFAR-10): argmax_j L_ij và Top-1 Accuracy (Mục 3.6.5).
- Đa nhãn (NIH ChestX-ray14):
    + AUROC trực tiếp từ logit (zero-shot không ngưỡng).
    + Ngưỡng kappa_j = argmax_kappa F1_j^val(kappa) trên tập Val rồi cố định khi Test (Mục 3.6.6).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Hàm sigmoid ổn định số học cho NumPy array."""
    clipped = np.clip(x, -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def evaluate_cifar10(
    logits: np.ndarray,
    y_true: np.ndarray,
    class_names: List[str],
) -> Dict:
    """Tính Top-1 Accuracy, Accuracy từng lớp và Confusion Matrix cho CIFAR-10."""
    preds = np.argmax(logits, axis=1)
    y_true = np.asarray(y_true, dtype=np.int64)
    top1_acc = float((preds == y_true).mean())

    cm = confusion_matrix(y_true, preds, labels=list(range(len(class_names))))
    rows = []
    for idx, cls_name in enumerate(class_names):
        total = int(cm[idx].sum())
        correct = int(cm[idx, idx])
        rows.append({
            "class_name": cls_name,
            "total": total,
            "correct": correct,
            "accuracy": float(correct / total) if total > 0 else float("nan"),
        })

    return {
        "top1_accuracy": top1_acc,
        "num_samples": int(len(y_true)),
        "per_class_df": pd.DataFrame(rows),
        "confusion_matrix": cm,
    }


def compute_multilabel_auroc(
    logits: np.ndarray,
    y_true: np.ndarray,
    label_names: List[str],
) -> Tuple[pd.DataFrame, float]:
    """Tính AUROC từng nhãn (không ngưỡng) và Mean AUROC trên 14 bệnh lý NIH."""
    rows = []
    valid_aurocs: List[float] = []
    for j, name in enumerate(label_names):
        col_y = y_true[:, j]
        n_pos = int(col_y.sum())
        n_neg = int(len(col_y) - n_pos)
        if n_pos == 0 or n_neg == 0:
            score = float("nan")
        else:
            score = float(roc_auc_score(col_y, logits[:, j]))
            valid_aurocs.append(score)
        rows.append({
            "label": name,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auroc": score,
        })
    mean_auroc = float(np.mean(valid_aurocs)) if valid_aurocs else float("nan")
    return pd.DataFrame(rows), mean_auroc


def find_optimal_thresholds(
    val_logits: np.ndarray,
    val_y_true: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tìm ngưỡng logit kappa_j tối đa hóa F1 từng lớp trên tập Validation.

    Dùng precision_recall_curve của scikit-learn (quy ước dự đoán dương khi score >= threshold,
    khớp hoàn toàn với công thức Y_hat_ij = 1[L_ij >= kappa_j] ở Phương trình (3.15)).
    """
    n_classes = val_y_true.shape[1]
    kappa = np.zeros(n_classes, dtype=np.float64)
    val_f1 = np.zeros(n_classes, dtype=np.float64)

    for j in range(n_classes):
        y_col = val_y_true[:, j]
        s_col = val_logits[:, j]
        if y_col.sum() == 0:
            kappa[j] = float(np.max(s_col) + 1.0)
            val_f1[j] = 0.0
            continue

        precision, recall, thresholds = precision_recall_curve(y_col, s_col)
        # precision/recall dài hơn thresholds đúng 1 phần tử (điểm cuối precision=1, recall=0)
        p = precision[:-1]
        r = recall[:-1]
        denom = p + r
        f1 = np.where(denom > 0.0, 2.0 * p * r / np.where(denom > 0.0, denom, 1.0), 0.0)
        best_idx = int(np.argmax(f1))
        kappa[j] = float(thresholds[best_idx])
        val_f1[j] = float(f1[best_idx])

    tau = sigmoid_np(kappa)
    return kappa, tau, val_f1


def evaluate_multilabel_f1(
    test_logits: np.ndarray,
    test_y_true: np.ndarray,
    thresholds: np.ndarray,
    label_names: List[str],
) -> Tuple[pd.DataFrame, float]:
    """Áp dụng ngưỡng cố định kappa_j lên tập Test để tính Precision, Recall, F1 và Macro-F1."""
    thresholds = np.asarray(thresholds, dtype=np.float64).reshape(1, -1)
    y_pred = (test_logits >= thresholds).astype(np.int64)

    rows = []
    f1_list: List[float] = []
    for j, name in enumerate(label_names):
        yt = test_y_true[:, j]
        yp = y_pred[:, j]
        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        f1_list.append(f1)
        rows.append({
            "label": name,
            "kappa": float(thresholds[0, j]),
            "tau": float(sigmoid_np(thresholds[0, j])),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        })

    macro_f1 = float(np.mean(f1_list)) if f1_list else float("nan")
    return pd.DataFrame(rows), macro_f1


def _find_global_threshold(val_logits: np.ndarray, val_y_true: np.ndarray) -> float:
    """Tìm một ngưỡng logit duy nhất dùng chung cho cả 14 lớp để tối đa hóa Macro-F1 trên Val."""
    candidates = np.unique(np.quantile(val_logits, np.linspace(0.05, 0.999, 200)))
    best_thr = float(candidates[0])
    best_macro = -1.0
    n_classes = val_y_true.shape[1]

    for thr in candidates:
        y_pred = (val_logits >= thr).astype(np.int64)
        tp = ((val_y_true == 1) & (y_pred == 1)).sum(axis=0)
        fp = ((val_y_true == 0) & (y_pred == 1)).sum(axis=0)
        fn = ((val_y_true == 1) & (y_pred == 0)).sum(axis=0)
        denom = 2 * tp + fp + fn
        f1_per_cls = np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1.0), 0.0)
        macro = float(f1_per_cls.sum() / n_classes)
        if macro > best_macro:
            best_macro = macro
            best_thr = float(thr)
    return best_thr


def run_threshold_ablation(
    val_logits: np.ndarray,
    val_y: np.ndarray,
    test_logits: np.ndarray,
    test_y: np.ndarray,
    label_names: List[str],
) -> pd.DataFrame:
    """So sánh 3 chiến lược ngưỡng trên cùng ma trận logit Test."""
    # 1. Ngưỡng riêng từng lớp tối ưu trên Validation (phương pháp chính ở Chương 3)
    kappa_per_cls, _, _ = find_optimal_thresholds(val_logits, val_y)
    df_per_cls, macro_per_cls = evaluate_multilabel_f1(test_logits, test_y, kappa_per_cls, label_names)

    # 2. Một ngưỡng chung duy nhất tối ưu trên Validation
    k_global = _find_global_threshold(val_logits, val_y)
    thr_global = np.full(len(label_names), k_global, dtype=np.float64)
    df_global, macro_global = evaluate_multilabel_f1(test_logits, test_y, thr_global, label_names)

    # 3. Ngưỡng cố định mặc định tau = 0.5 <=> kappa = 0.0
    thr_half = np.zeros(len(label_names), dtype=np.float64)
    df_half, macro_half = evaluate_multilabel_f1(test_logits, test_y, thr_half, label_names)

    return pd.DataFrame([
        {
            "strategy": "val_per_class",
            "description": "Ngưỡng riêng κ_j chọn trên Validation",
            "threshold_summary": f"min={kappa_per_cls.min():.3f}, max={kappa_per_cls.max():.3f}",
            "mean_precision": float(df_per_cls["precision"].mean()),
            "mean_recall": float(df_per_cls["recall"].mean()),
            "macro_f1": macro_per_cls,
            "avg_predicted_labels_per_img": float((test_logits >= kappa_per_cls[None, :]).sum(axis=1).mean()),
        },
        {
            "strategy": "val_global_single",
            "description": "Một ngưỡng chung chọn trên Validation",
            "threshold_summary": f"κ={k_global:.3f} (τ={float(sigmoid_np(k_global)):.3f})",
            "mean_precision": float(df_global["precision"].mean()),
            "mean_recall": float(df_global["recall"].mean()),
            "macro_f1": macro_global,
            "avg_predicted_labels_per_img": float((test_logits >= thr_global[None, :]).sum(axis=1).mean()),
        },
        {
            "strategy": "fixed_prob_0.5",
            "description": "Ngưỡng cố định τ=0.5 (κ=0.0)",
            "threshold_summary": "κ=0.000 (τ=0.500)",
            "mean_precision": float(df_half["precision"].mean()),
            "mean_recall": float(df_half["recall"].mean()),
            "macro_f1": macro_half,
            "avg_predicted_labels_per_img": float((test_logits >= thr_half[None, :]).sum(axis=1).mean()),
        },
    ])


def select_qualitative_cases(
    test_meta: pd.DataFrame,
    y_true: np.ndarray,
    siglip_probs: np.ndarray,
    med_probs: np.ndarray,
    siglip_preds: np.ndarray,
    med_preds: np.ndarray,
    label_names: List[str],
    n_cases: int = 6,
) -> pd.DataFrame:
    """Lọc tự động 6 ca X-quang tiêu biểu cho phân tích định tính và phân tích lỗi (Mục 4.6.1)."""
    selected: List[Dict] = []
    used_indices: set[int] = set()

    def _format_preds(row_probs: np.ndarray, row_preds: np.ndarray, top_k: int = 3) -> str:
        pos_idx = np.where(row_preds == 1)[0]
        if len(pos_idx) > 0:
            order = pos_idx[np.argsort(-row_probs[pos_idx])][:top_k]
            return ", ".join(f"{label_names[j]} ({row_probs[j]:.2f})" for j in order)
        top_idx = np.argsort(-row_probs)[:2]
        return "No Finding [top: " + ", ".join(f"{label_names[j]} ({row_probs[j]:.2f})" for j in top_idx) + "]"

    def _add_case(idx: int, category: str) -> None:
        if idx in used_indices or len(selected) >= n_cases:
            return
        used_indices.add(idx)
        gt_idx = np.where(y_true[idx] == 1)[0]
        gt_str = ", ".join(label_names[j] for j in gt_idx) if len(gt_idx) > 0 else "No Finding"
        selected.append({
            "case_category": category,
            "image_index": str(test_meta.iloc[idx]["Image Index"]),
            "patient_id": int(test_meta.iloc[idx]["Patient ID"]),
            "ground_truth": gt_str,
            "siglip384_pred": _format_preds(siglip_probs[idx], siglip_preds[idx]),
            "medsiglip448_pred": _format_preds(med_probs[idx], med_preds[idx]),
        })

    # 1. Ca đa nhãn MedSigLIP đoán đúng hoàn toàn (>= 2 bệnh lý)
    med_exact = np.all(med_preds == y_true, axis=1)
    multi_mask = y_true.sum(axis=1) >= 2
    cand = np.where(med_exact & multi_mask)[0]
    if len(cand) > 0:
        scores = (med_probs[cand] * y_true[cand]).sum(axis=1)
        _add_case(int(cand[np.argmax(scores)]), "Đúng đa nhãn (MedSigLIP)")

    # 2 & 3. Ca MedSigLIP đoán đúng nhưng SigLIP đoán sai
    sig_exact = np.all(siglip_preds == y_true, axis=1)
    cand = np.where(med_exact & (~sig_exact) & (y_true.sum(axis=1) >= 1))[0]
    if len(cand) > 0:
        # Ưu tiên ca có biên độ chênh lệch xác suất dương lớn nhất
        advantage = ((med_probs[cand] - siglip_probs[cand]) * y_true[cand]).sum(axis=1)
        for pos in np.argsort(-advantage)[:2]:
            _add_case(int(cand[pos]), "MedSigLIP thắng SigLIP")

    # 4. Ca bỏ sót tổn thương nhỏ (Nodule hoặc Mass)
    for target in ("Nodule", "Mass"):
        if target in label_names:
            j = label_names.index(target)
            cand = np.where((y_true[:, j] == 1) & (med_preds[:, j] == 0) & (siglip_preds[:, j] == 0))[0]
            if len(cand) > 0:
                _add_case(int(cand[np.argmin(med_probs[cand, j])]), f"Bỏ sót tổn thương nhỏ ({target})")
                break

    # 5. Ca nhãn gốc là No Finding nhưng MedSigLIP chấm điểm rất cao (nghi ngờ nhiễu nhãn NLP)
    nf_mask = y_true.sum(axis=1) == 0
    cand = np.where(nf_mask & (med_preds.sum(axis=1) >= 1))[0]
    if len(cand) > 0:
        max_p = med_probs[cand].max(axis=1)
        _add_case(int(cand[np.argmax(max_p)]), "Nghi vấn nhiễu nhãn (No Finding)")

    # 6. Ca dự phòng: bất kỳ ca lỗi còn lại có độ sai lệch cao nhất
    if len(selected) < n_cases:
        err_scores = np.abs(med_probs - y_true).sum(axis=1)
        for idx in np.argsort(-err_scores):
            _add_case(int(idx), "Ca sai khác biệt cao")
            if len(selected) >= n_cases:
                break

    return pd.DataFrame(selected)
