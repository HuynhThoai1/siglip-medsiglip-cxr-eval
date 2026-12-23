"""Bước 5 (CPU): Gộp đầu ra từ 4 máy Kaggle, kiểm tra chéo split_sha256 và xuất report_assets/.

Đầu ra:
    report_assets/tables/*.csv        (toàn bộ bảng số liệu cho Chương 4)
    report_assets/figures/*.png       (toàn bộ biểu đồ 300 DPI)
    report_assets/experiment_notes.md (tóm tắt tự động phục vụ viết Chương 4 & 5)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.config import (  # noqa: E402
    CIFAR10_CLASSES,
    NIH_PATHOLOGIES,
    OUTPUTS_DIR,
    REPORT_ASSETS_DIR,
    RESIZE_METHOD,
    TEXT_MAX_LENGTH,
)
from src.data import _summarize_split, build_nih_stats_dataframe, compute_split_sha256, index_nih_image_paths  # noqa: E402
from src.metrics import (  # noqa: E402
    compute_multilabel_auroc,
    evaluate_cifar10,
    evaluate_multilabel_f1,
    find_optimal_thresholds,
    run_threshold_ablation,
    select_qualitative_cases,
)
from src.model_utils import compute_scores  # noqa: E402
from src.plotting import (  # noqa: E402
    plot_benchmark_cost,
    plot_cifar10_confusion_matrices,
    plot_cifar10_per_class,
    plot_nih_auroc_comparison,
    plot_nih_label_distribution,
    plot_prompt_sensitivity,
    plot_qualitative_grid,
    plot_roc_curves,
    plot_score_distributions,
)


def _load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_model_nih_outputs(run_dir: Path, model_key: str) -> Dict:
    val_emb = np.load(run_dir / f"nih_{model_key}_val_emb.npy")
    test_emb = np.load(run_dir / f"nih_{model_key}_test_emb.npy")
    text_npz = np.load(run_dir / f"nih_{model_key}_text_emb.npz", allow_pickle=False)
    meta_path = run_dir / f"nih_{model_key}_meta.json"
    val_y = np.load(run_dir / "nih_val_y.npy")
    test_y = np.load(run_dir / "nih_test_y.npy")
    val_meta_path = run_dir / "nih_val_meta.csv"
    val_meta = pd.read_csv(val_meta_path) if val_meta_path.is_file() else None
    test_meta = pd.read_csv(run_dir / "nih_test_meta.csv")
    meta = None
    if meta_path.is_file():
        try:
            loaded = _load_json(meta_path)
            if "split_sha256" in loaded:
                meta = loaded
            else:
                print(f"[RECOVER] {meta_path.name} thiếu khóa split_sha256; sẽ khôi phục từ CSV meta.")
        except (json.JSONDecodeError, ValueError, KeyError) as exc:
            print(f"[RECOVER] {meta_path.name} bị lỗi/cắt cụt ({exc}); sẽ khôi phục split_sha256 từ CSV meta.")
    if meta is None:
        # Khôi phục split_sha256 trực tiếp từ nih_val_meta.csv + nih_test_meta.csv nếu thiếu/hỏng *_meta.json
        if val_meta is None:
            raise FileNotFoundError(f"Thiếu/hỏng {meta_path.name} và không có nih_val_meta.csv trong {run_dir}")
        recovered_sha = compute_split_sha256(
            val_meta["Image Index"].astype(str).tolist(),
            test_meta["Image Index"].astype(str).tolist(),
        )
        meta = {
            "model_key": model_key,
            "split_sha256": recovered_sha,
            "use_amp_fp16": "unknown (recovered from CSV meta)",
        }
        print(f"[RECOVER] Đã khôi phục split_sha256 cho {model_key} từ CSV meta: {recovered_sha[:16]}...")
    return {
        "val_emb": val_emb,
        "test_emb": test_emb,
        "prompt_v1": text_npz["prompt_v1"],
        "prompt_v2": text_npz["prompt_v2"],
        "logit_scale": float(text_npz["logit_scale"]),
        "logit_bias": float(text_npz["logit_bias"]),
        "meta": meta,
        "val_y": val_y,
        "test_y": test_y,
        "val_meta": val_meta,
        "test_meta": test_meta,
    }


def _verify_split_hashes(hashes: Dict[str, str]) -> str:
    unique = set(hashes.values())
    if len(unique) != 1:
        detail = "\n".join(f"  - {k}: {v}" for k, v in hashes.items())
        raise ValueError(f"MISMATCH split_sha256 giữa các máy Kaggle!\n{detail}")
    verified = next(iter(unique))
    print(f"[OK] split_sha256 verified across all runs ({', '.join(hashes.keys())}): {verified[:16]}...")
    return verified


def analyze_and_export(
    outputs_dir: Path,
    assets_dir: Path,
    nih_data_dir: Path | None = None,
    k1_dir: Path | None = None,
    k2_dir: Path | None = None,
    k3_dir: Path | None = None,
    k4_dir: Path | None = None,
) -> None:
    tables_dir = assets_dir / "tables"
    figures_dir = assets_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    k1_dir = Path(k1_dir) if k1_dir else outputs_dir / "kaggle_01"
    k2_dir = Path(k2_dir) if k2_dir else outputs_dir / "kaggle_02"
    k3_dir = Path(k3_dir) if k3_dir else outputs_dir / "kaggle_03"
    k4_dir = Path(k4_dir) if k4_dir else outputs_dir / "kaggle_04"

    # --- 1. Tải dữ liệu bắt buộc của NIH (Kaggle #2 và #3) ---
    sig_data = _load_model_nih_outputs(k2_dir, "siglip384")
    med_data = _load_model_nih_outputs(k3_dir, "medsiglip448")

    hashes = {
        "kaggle_02_siglip384": sig_data["meta"]["split_sha256"],
        "kaggle_03_medsiglip448": med_data["meta"]["split_sha256"],
    }
    if (k1_dir / "split_sha256.txt").is_file():
        hashes["kaggle_01"] = (k1_dir / "split_sha256.txt").read_text(encoding="utf-8").strip()

    verified_sha = _verify_split_hashes(hashes)
    assert np.array_equal(sig_data["val_y"], med_data["val_y"]), "Nhãn Val không khớp!"
    assert np.array_equal(sig_data["test_y"], med_data["test_y"]), "Nhãn Test không khớp!"

    val_y = sig_data["val_y"]
    test_y = sig_data["test_y"]
    test_meta = sig_data["test_meta"]

    # --- 2. Tổng hợp thống kê NIH, Kiểm chứng nhánh text & CIFAR-10 từ Kaggle #1 ---
    notes_lines = [
        "# Ghi chú kết quả thực nghiệm (tự động sinh cho Chương 4 & 5)",
        "",
        f"- **Mã băm chia tập (`split_sha256`):** `{verified_sha}` (0 bệnh nhân trùng Val/Test)",
        f"- **Tiền xử lý thống nhất:** resize `{RESIZE_METHOD}`, chuẩn hóa `[-1, 1]`, pad văn bản `{TEXT_MAX_LENGTH}` token",
        f"- **Độ chính xác chạy GPU:** SigLIP-384 `use_amp_fp16={sig_data['meta'].get('use_amp_fp16')}`, "
        f"MedSigLIP-448 `use_amp_fp16={med_data['meta'].get('use_amp_fp16')}`",
        "",
    ]

    val_meta = sig_data["val_meta"] if sig_data["val_meta"] is not None else med_data["val_meta"]
    val_summary_fb = _summarize_split(val_meta, val_y) if val_meta is not None else None
    test_summary_fb = _summarize_split(test_meta, test_y)

    if (k1_dir / "nih_split_summary.csv").is_file():
        split_df = pd.read_csv(k1_dir / "nih_split_summary.csv")
        split_df.to_csv(tables_dir / "nih_dataset_distribution.csv", index=False, encoding="utf-8")
        plot_nih_label_distribution(split_df, figures_dir / "nih_label_distribution.png")
    elif val_summary_fb is not None:
        # Dự phòng: tính trực tiếp từ output NB #2/#3 khi NB #1 không gắn dataset NIH
        split_stats_fb = {"val": val_summary_fb, "test": test_summary_fb}
        split_df = build_nih_stats_dataframe(split_stats_fb)
        split_df.to_csv(tables_dir / "nih_dataset_distribution.csv", index=False, encoding="utf-8")
        plot_nih_label_distribution(split_df, figures_dir / "nih_label_distribution.png")
        print("[OK] Đã tự tính lại phân bố nhãn NIH từ output Kaggle #2/#3 (không cần chạy lại Kaggle #1).")

    if val_summary_fb is not None:
        notes_lines.extend([
            f"- **Tập Validation NIH:** `{val_summary_fb['num_images']}` ảnh, `{val_summary_fb['num_patients']}` bệnh nhân (`No Finding`: `{val_summary_fb['no_finding_count']}`)",
            f"- **Tập Test NIH:** `{test_summary_fb['num_images']}` ảnh, `{test_summary_fb['num_patients']}` bệnh nhân (`No Finding`: `{test_summary_fb['no_finding_count']}`)",
            "",
        ])

    if (k1_dir / "checkpoint_inspection.json").is_file():
        insp = _load_json(k1_dir / "checkpoint_inspection.json")
        tb = insp["text_branch_comparison"]
        lp = insp["logit_params"]
        notes_lines.extend([
            "## 1. Kiểm chứng nhánh văn bản (đối chiếu Mục 3.5.5)",
            f"- Tokenizer giống hệt trên 14 prompt: `{insp['tokenizer_exact_match_on_prompts']}`",
            f"- Tất cả tensor nhánh text giống hệt: `{tb['all_tensors_identical']}` "
            f"({tb['num_exact_equal']}/{tb['total_common_tensors']} tensor)",
            f"- Cosine trung bình giữa vector Z_T hai mô hình: `{tb['mean_cosine_sim_text_embeds']:.4f}`",
            f"- SigLIP-384: `lambda={lp['siglip384']['logit_scale']:.4f}`, "
            f"`t={lp['siglip384']['temperature_inv']:.2f}`, `b={lp['siglip384']['logit_bias']:.4f}`",
            f"- MedSigLIP-448: `lambda={lp['medsiglip448']['logit_scale']:.4f}`, "
            f"`t={lp['medsiglip448']['temperature_inv']:.2f}`, `b={lp['medsiglip448']['logit_bias']:.4f}`",
            "",
        ])
        if (k1_dir / "text_weight_diff.csv").is_file():
            pd.read_csv(k1_dir / "text_weight_diff.csv").to_csv(
                tables_dir / "text_weight_diff.csv", index=False, encoding="utf-8"
            )

    if (k1_dir / "cifar10_per_class.csv").is_file() and (k1_dir / "cifar10_metrics.json").is_file():
        cifar_meta = _load_json(k1_dir / "cifar10_metrics.json")
        cifar_df = pd.read_csv(k1_dir / "cifar10_per_class.csv")
        cifar_df.to_csv(tables_dir / "cifar10_per_class.csv", index=False, encoding="utf-8")
        plot_cifar10_per_class(cifar_df, figures_dir / "cifar10_per_class_accuracy.png")

        if (k1_dir / "cifar10_siglip384_logits.npy").is_file():
            c_y = np.load(k1_dir / "cifar10_y_true.npy")
            c_sig = evaluate_cifar10(np.load(k1_dir / "cifar10_siglip384_logits.npy"), c_y, CIFAR10_CLASSES)
            c_med = evaluate_cifar10(np.load(k1_dir / "cifar10_medsiglip448_logits.npy"), c_y, CIFAR10_CLASSES)
            plot_cifar10_confusion_matrices(
                c_sig["confusion_matrix"],
                c_med["confusion_matrix"],
                CIFAR10_CLASSES,
                figures_dir / "cifar10_confusion_matrices.png",
            )

        notes_lines.extend([
            "## 2. Kết quả phân loại đơn nhãn CIFAR-10",
            f"- SigLIP-So400m-384 Top-1 Accuracy: **{cifar_meta['siglip384_top1_acc']*100:.2f}%**",
            f"- MedSigLIP-448 Top-1 Accuracy: **{cifar_meta['medsiglip448_top1_acc']*100:.2f}%**",
            f"- Chênh lệch (Med − SigLIP): **{cifar_meta['delta_top1_acc']*100:+.2f} điểm %**",
            "",
        ])

    # --- 3. Tính toán toàn bộ bảng NIH trên CPU từ Z_I đã lưu ---
    _, sig_val_v1, _ = compute_scores(sig_data["val_emb"], sig_data["prompt_v1"], sig_data["logit_scale"], sig_data["logit_bias"])
    _, sig_test_v1, sig_prob_v1 = compute_scores(sig_data["test_emb"], sig_data["prompt_v1"], sig_data["logit_scale"], sig_data["logit_bias"])
    _, sig_val_v2, _ = compute_scores(sig_data["val_emb"], sig_data["prompt_v2"], sig_data["logit_scale"], sig_data["logit_bias"])
    _, sig_test_v2, _ = compute_scores(sig_data["test_emb"], sig_data["prompt_v2"], sig_data["logit_scale"], sig_data["logit_bias"])

    _, med_val_v1, _ = compute_scores(med_data["val_emb"], med_data["prompt_v1"], med_data["logit_scale"], med_data["logit_bias"])
    _, med_test_v1, med_prob_v1 = compute_scores(med_data["test_emb"], med_data["prompt_v1"], med_data["logit_scale"], med_data["logit_bias"])
    _, med_val_v2, _ = compute_scores(med_data["val_emb"], med_data["prompt_v2"], med_data["logit_scale"], med_data["logit_bias"])
    _, med_test_v2, _ = compute_scores(med_data["test_emb"], med_data["prompt_v2"], med_data["logit_scale"], med_data["logit_bias"])

    # Kết quả chính (Prompt V1)
    sig_auroc_v1, sig_mean_auroc_v1 = compute_multilabel_auroc(sig_test_v1, test_y, NIH_PATHOLOGIES)
    med_auroc_v1, med_mean_auroc_v1 = compute_multilabel_auroc(med_test_v1, test_y, NIH_PATHOLOGIES)

    kappa_sig_v1, _, _ = find_optimal_thresholds(sig_val_v1, val_y)
    kappa_med_v1, _, _ = find_optimal_thresholds(med_val_v1, val_y)

    sig_f1_df, sig_macro_f1_v1 = evaluate_multilabel_f1(sig_test_v1, test_y, kappa_sig_v1, NIH_PATHOLOGIES)
    med_f1_df, med_macro_f1_v1 = evaluate_multilabel_f1(med_test_v1, test_y, kappa_med_v1, NIH_PATHOLOGIES)

    main_df = pd.DataFrame({
        "label": NIH_PATHOLOGIES,
        "test_pos": sig_auroc_v1["n_pos"],
        "siglip_auroc": sig_auroc_v1["auroc"],
        "medsiglip_auroc": med_auroc_v1["auroc"],
        "delta_auroc": med_auroc_v1["auroc"] - sig_auroc_v1["auroc"],
        "siglip_kappa": sig_f1_df["kappa"],
        "siglip_tau": sig_f1_df["tau"],
        "siglip_f1": sig_f1_df["f1"],
        "medsiglip_kappa": med_f1_df["kappa"],
        "medsiglip_tau": med_f1_df["tau"],
        "medsiglip_f1": med_f1_df["f1"],
        "delta_f1": med_f1_df["f1"] - sig_f1_df["f1"],
    })
    main_df.to_csv(tables_dir / "nih_main_results_prompt_v1.csv", index=False, encoding="utf-8")
    plot_nih_auroc_comparison(main_df, figures_dir / "nih_auroc_comparison_v1.png")
    plot_roc_curves(test_y, sig_test_v1, med_test_v1, NIH_PATHOLOGIES, figures_dir / "nih_roc_curves.png")
    plot_score_distributions(test_y, med_prob_v1, kappa_med_v1, NIH_PATHOLOGIES, figures_dir / "nih_score_distributions_medsiglip.png")

    # Độ nhạy Prompt (V1 vs V2)
    sig_auroc_v2, sig_mean_auroc_v2 = compute_multilabel_auroc(sig_test_v2, test_y, NIH_PATHOLOGIES)
    med_auroc_v2, med_mean_auroc_v2 = compute_multilabel_auroc(med_test_v2, test_y, NIH_PATHOLOGIES)
    k_sig_v2, _, _ = find_optimal_thresholds(sig_val_v2, val_y)
    k_med_v2, _, _ = find_optimal_thresholds(med_val_v2, val_y)
    _, sig_macro_f1_v2 = evaluate_multilabel_f1(sig_test_v2, test_y, k_sig_v2, NIH_PATHOLOGIES)
    _, med_macro_f1_v2 = evaluate_multilabel_f1(med_test_v2, test_y, k_med_v2, NIH_PATHOLOGIES)

    prompt_df = pd.DataFrame({
        "label": NIH_PATHOLOGIES,
        "siglip_auroc_v1": sig_auroc_v1["auroc"],
        "siglip_auroc_v2": sig_auroc_v2["auroc"],
        "siglip_delta_auroc": sig_auroc_v2["auroc"] - sig_auroc_v1["auroc"],
        "medsiglip_auroc_v1": med_auroc_v1["auroc"],
        "medsiglip_auroc_v2": med_auroc_v2["auroc"],
        "medsiglip_delta_auroc": med_auroc_v2["auroc"] - med_auroc_v1["auroc"],
    })
    prompt_df.to_csv(tables_dir / "nih_prompt_sensitivity.csv", index=False, encoding="utf-8")
    plot_prompt_sensitivity(prompt_df, figures_dir / "nih_prompt_sensitivity_delta_auroc.png")

    # Ablation ngưỡng quyết định
    abl_sig = run_threshold_ablation(sig_val_v1, val_y, sig_test_v1, test_y, NIH_PATHOLOGIES)
    abl_sig.insert(0, "model", "SigLIP-So400m-384")
    abl_med = run_threshold_ablation(med_val_v1, val_y, med_test_v1, test_y, NIH_PATHOLOGIES)
    abl_med.insert(0, "model", "MedSigLIP-448")
    abl_df = pd.concat([abl_sig, abl_med], ignore_index=True)
    abl_df.to_csv(tables_dir / "nih_threshold_ablation.csv", index=False, encoding="utf-8")

    # Lọc các ca phân tích định tính / lỗi
    sig_preds_v1 = (sig_test_v1 >= kappa_sig_v1[None, :]).astype(np.int64)
    med_preds_v1 = (med_test_v1 >= kappa_med_v1[None, :]).astype(np.int64)
    cases_df = select_qualitative_cases(
        test_meta, test_y, sig_prob_v1, med_prob_v1, sig_preds_v1, med_preds_v1, NIH_PATHOLOGIES, n_cases=6
    )
    cases_df.to_csv(tables_dir / "nih_qualitative_cases.csv", index=False, encoding="utf-8")

    if nih_data_dir is not None and nih_data_dir.is_dir():
        img_map = index_nih_image_paths(nih_data_dir)
        plot_qualitative_grid(cases_df, img_map, figures_dir / "nih_qualitative_grid.png")

    notes_lines.extend([
        "## 3. Kết quả phân loại đa nhãn NIH ChestX-ray14",
        f"- **Prompt V1 — Mean AUROC (không ngưỡng):** SigLIP-384 = **{sig_mean_auroc_v1:.4f}**, MedSigLIP-448 = **{med_mean_auroc_v1:.4f}** (Δ = {med_mean_auroc_v1 - sig_mean_auroc_v1:+.4f})",
        f"- **Prompt V1 — Macro-F1 (ngưỡng κ_j chọn trên Val):** SigLIP-384 = **{sig_macro_f1_v1:.4f}**, MedSigLIP-448 = **{med_macro_f1_v1:.4f}** (Δ = {med_macro_f1_v1 - sig_macro_f1_v1:+.4f})",
        f"- **Prompt V2 — Mean AUROC:** SigLIP-384 = `{sig_mean_auroc_v2:.4f}`, MedSigLIP-448 = `{med_mean_auroc_v2:.4f}`",
        f"- **Prompt V2 — Macro-F1:** SigLIP-384 = `{sig_macro_f1_v2:.4f}`, MedSigLIP-448 = `{med_macro_f1_v2:.4f}`",
        "",
    ])

    # --- 4. Tổng hợp chi phí suy luận từ Kaggle #4 ---
    if (k4_dir / "benchmark_cost.csv").is_file():
        bench_df = pd.read_csv(k4_dir / "benchmark_cost.csv")
        bench_df.to_csv(tables_dir / "benchmark_cost.csv", index=False, encoding="utf-8")
        plot_benchmark_cost(bench_df, figures_dir / "benchmark_inference_cost.png")
        notes_lines.append("## 4. Chi phí suy luận (cùng 1 GPU)")
        if (k4_dir / "benchmark_env.json").is_file():
            benv = _load_json(k4_dir / "benchmark_env.json").get("environment", {})
            notes_lines.append(f"- GPU benchmark: `{benv.get('gpu_name')}` ({benv.get('gpu_vram_gb')} GB VRAM)")
        for bs in sorted(bench_df["batch_size"].unique()):
            sub_s = bench_df[(bench_df["model_key"] == "siglip384") & (bench_df["batch_size"] == bs)]
            sub_m = bench_df[(bench_df["model_key"] == "medsiglip448") & (bench_df["batch_size"] == bs)]
            if not sub_s.empty and not sub_m.empty:
                ls = float(sub_s["latency_ms_per_image"].iloc[0])
                lm = float(sub_m["latency_ms_per_image"].iloc[0])
                vs = float(sub_s["peak_vram_allocated_mb"].iloc[0])
                vm = float(sub_m["peak_vram_allocated_mb"].iloc[0])
                ratio = (lm / ls) if np.isfinite(ls) and ls > 0 and np.isfinite(lm) else float("nan")
                notes_lines.append(
                    f"- Batch {bs}: Latency SigLIP `{ls:.2f}` vs MedSigLIP `{lm:.2f}` ms/ảnh (tỷ lệ `{ratio:.2f}x`) | "
                    f"VRAM `{vs:.0f}` vs `{vm:.0f}` MB"
                )
        notes_lines.append("")

    notes_lines.extend([
        "## 5. Lưu ý diễn giải khi viết Chương 4 & 5",
        "- Nhấn mạnh **AUROC** là phép đo zero-shot không dùng nhãn/ngưỡng, còn **Macro-F1** là zero-shot *có ngưỡng giám sát* (chọn trên Val).",
        "- Không quy toàn bộ chênh lệch cho dữ liệu y khoa vì độ phân giải (384→448) và checkpoint gốc ngay trước bước tinh chỉnh vẫn là biến nhiễu chưa tách riêng.",
        "- Kết quả điểm đối sánh `P = σ(L)` chưa được hiệu chỉnh thành xác suất lâm sàng.",
    ])

    notes_path = assets_dir / "experiment_notes.md"
    notes_path.write_text("\n".join(notes_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Đã xuất toàn bộ report_assets -> {assets_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bước 5: Gộp output 4 máy Kaggle và xuất report_assets/")
    parser.add_argument("--outputs_dir", type=str, default=str(OUTPUTS_DIR))
    parser.add_argument("--assets_dir", type=str, default=str(REPORT_ASSETS_DIR))
    parser.add_argument("--nih_data_dir", type=str, default=None, help="Tùy chọn: để vẽ lưới ảnh X-quang định tính")
    parser.add_argument("--k1_dir", type=str, default=None, help="Ghi đè thư mục output Kaggle #1")
    parser.add_argument("--k2_dir", type=str, default=None, help="Ghi đè thư mục output Kaggle #2")
    parser.add_argument("--k3_dir", type=str, default=None, help="Ghi đè thư mục output Kaggle #3")
    parser.add_argument("--k4_dir", type=str, default=None, help="Ghi đè thư mục output Kaggle #4")
    args = parser.parse_args()

    nih_dir = Path(args.nih_data_dir) if args.nih_data_dir else None
    analyze_and_export(
        Path(args.outputs_dir),
        Path(args.assets_dir),
        nih_data_dir=nih_dir,
        k1_dir=Path(args.k1_dir) if args.k1_dir else None,
        k2_dir=Path(args.k2_dir) if args.k2_dir else None,
        k3_dir=Path(args.k3_dir) if args.k3_dir else None,
        k4_dir=Path(args.k4_dir) if args.k4_dir else None,
    )


if __name__ == "__main__":
    main()
