"""Kaggle #1: Thống kê split NIH, kiểm chứng nhánh văn bản 2 checkpoint và chạy CIFAR-10.

Đầu ra mặc định: outputs/kaggle_01/
    - checkpoint_inspection.json  (so cấu hình, tokenizer, (lambda, t, b), tóm tắt nhánh text)
    - text_weight_diff.csv        (so từng cặp tensor text_model.* giữa 2 checkpoint)
    - cifar10_siglip384_logits.npy, cifar10_medsiglip448_logits.npy, cifar10_y_true.npy
    - cifar10_metrics.json, cifar10_per_class.csv
    - nih_split_stats.json, nih_split_summary.csv, split_sha256.txt (nếu có gắn dataset NIH)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.config import (  # noqa: E402
    CIFAR10_CLASSES,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    MODEL_SPECS,
    NIH_VAL_PATIENT_RATIO,
    OUTPUTS_DIR,
    RESIZE_METHOD,
    SEED,
    TEXT_MAX_LENGTH,
    USE_AMP_FP16,
    build_cifar10_prompts,
    get_nih_prompts,
    resolve_nih_data_dir,
    save_prompts_json,
)
from src.data import (  # noqa: E402
    build_nih_splits,
    build_nih_stats_dataframe,
    load_cifar10_test_dataset,
    set_seed,
)
from src.metrics import evaluate_cifar10  # noqa: E402
from src.model_utils import (  # noqa: E402
    compare_checkpoints_text_branch,
    compute_scores,
    encode_texts,
    extract_image_embeddings,
    get_environment_info,
    load_siglip_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kaggle #1: Inspection + CIFAR-10")
    parser.add_argument("--nih_data_dir", type=str, default=None, help="Đường dẫn thư mục NIH (tùy chọn)")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUTS_DIR / "kaggle_01"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_samples", type=int, default=None, help="Giới hạn ảnh CIFAR-10 để smoke test")
    parser.add_argument("--use_amp_fp16", action="store_true", default=USE_AMP_FP16)
    parser.add_argument("--hf_token", type=str, default=None)
    return parser.parse_args()


def _run_cifar10_for_model(
    model_key: str,
    model: torch.nn.Module,
    tokenizer,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_samples: int | None,
    use_amp_fp16: bool,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Chạy suy luận zero-shot trên tập test CIFAR-10 cho một checkpoint."""
    spec = MODEL_SPECS[model_key]
    ds = load_cifar10_test_dataset(DATA_RAW_DIR / "cifar10", spec.image_size)
    if max_samples is not None:
        ds = Subset(ds, list(range(min(max_samples, len(ds)))))

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    prompts = build_cifar10_prompts()
    text_out = encode_texts(model, tokenizer, prompts, device)
    img_embeds = extract_image_embeddings(
        model, loader, device, use_amp_fp16=use_amp_fp16, desc=f"CIFAR-10 {model_key}"
    )

    # Thu nhãn thật trực tiếp từ ds.targets (tránh chạy lại transform resize 10.000 lần)
    if isinstance(ds, Subset):
        y_true = np.array([int(ds.dataset.targets[i]) for i in ds.indices], dtype=np.int64)
    else:
        y_true = np.array([int(t) for t in ds.targets], dtype=np.int64)
    _, logits, _ = compute_scores(
        img_embeds,
        text_out["text_embeds"],
        text_out["logit_scale"],
        text_out["logit_bias"],
    )
    metrics = evaluate_cifar10(logits, y_true, CIFAR10_CLASSES)
    return logits, y_true, metrics


def main() -> None:
    args = parse_args()
    set_seed(SEED)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Lưu khóa bộ prompt cố định vào data/processed/prompts.json
    prompts_path = save_prompts_json(DATA_PROCESSED_DIR / "prompts.json")
    print(f"[OK] Đã lưu prompts cố định: {prompts_path}")

    # 2. Thống kê chia tập NIH nếu tìm thấy dataset (để có split_sha256 sớm)
    nih_split_sha = None
    try:
        nih_dir = resolve_nih_data_dir(args.nih_data_dir)
        splits = build_nih_splits(
            data_dir=nih_dir,
            val_patient_ratio=NIH_VAL_PATIENT_RATIO,
            seed=SEED,
            save_processed_dir=DATA_PROCESSED_DIR,
        )
        nih_split_sha = splits["split_sha256"]
        stats_df = build_nih_stats_dataframe(splits["stats"])
        stats_df.to_csv(out_dir / "nih_split_summary.csv", index=False, encoding="utf-8")
        with (out_dir / "nih_split_stats.json").open("w", encoding="utf-8") as f:
            json.dump(splits["stats"], f, indent=2, ensure_ascii=False, default=str)
        (out_dir / "split_sha256.txt").write_text(nih_split_sha + "\n", encoding="utf-8")
        print(f"[OK] NIH split_sha256: {nih_split_sha[:16]}... (0 trùng bệnh nhân)")
    except FileNotFoundError as exc:
        print(f"[WARN] Bỏ qua thống kê NIH trên Kaggle #1: {exc}")

    # 3. Chạy lần lượt từng checkpoint trên GPU để không giữ 2 model 878M tham số cùng lúc (tránh OOM)
    sig_spec = MODEL_SPECS["siglip384"]
    med_spec = MODEL_SPECS["medsiglip448"]

    print(f"[LOAD] Đang nạp {sig_spec.model_id} trên {device}...")
    sig_model, sig_tok, sig_proc = load_siglip_checkpoint(sig_spec.model_id, device, hf_token=args.hf_token)
    sig_logits, y_true_sig, sig_metrics = _run_cifar10_for_model(
        "siglip384", sig_model, sig_tok, device, args.batch_size, args.num_workers, args.max_samples, args.use_amp_fp16
    )
    # Lưu sớm kết quả SigLIP-384 ngay khi chạy xong để không mất dữ liệu nếu bước sau lỗi
    np.save(out_dir / "cifar10_siglip384_logits.npy", sig_logits)
    np.save(out_dir / "cifar10_y_true.npy", y_true_sig)
    # Chuyển nhánh ảnh/text về CPU để giải phóng VRAM trước khi nạp MedSigLIP-448
    sig_model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[LOAD] Đang nạp {med_spec.model_id} trên {device}...")
    med_model, med_tok, med_proc = load_siglip_checkpoint(med_spec.model_id, device, hf_token=args.hf_token)
    med_logits, y_true_med, med_metrics = _run_cifar10_for_model(
        "medsiglip448", med_model, med_tok, device, args.batch_size, args.num_workers, args.max_samples, args.use_amp_fp16
    )
    np.save(out_dir / "cifar10_medsiglip448_logits.npy", med_logits)
    med_model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert np.array_equal(y_true_sig, y_true_med), "Thứ tự nhãn CIFAR-10 không khớp giữa 2 model!"

    # 4. So sánh nhánh văn bản trên CPU (chỉ 14 prompt ngắn nên chạy rất nhanh, tốn 0 VRAM)
    nih_prompts_v1 = get_nih_prompts("prompt_v1")
    inspection, diff_df = compare_checkpoints_text_branch(
        sig_model, sig_tok, med_model, med_tok, nih_prompts_v1, torch.device("cpu")
    )
    inspection["environment"] = get_environment_info()
    inspection["resize_method"] = RESIZE_METHOD
    inspection["text_max_length"] = TEXT_MAX_LENGTH
    inspection["use_amp_fp16"] = bool(args.use_amp_fp16)
    inspection["nih_split_sha256"] = nih_split_sha
    inspection["processor_configs"] = {"siglip384": sig_proc, "medsiglip448": med_proc}

    diff_df.to_csv(out_dir / "text_weight_diff.csv", index=False, encoding="utf-8")
    with (out_dir / "checkpoint_inspection.json").open("w", encoding="utf-8") as f:
        json.dump(inspection, f, indent=2, ensure_ascii=False, default=str)
    print(
        "[OK] Kiểm chứng nhánh văn bản xong | all_tensors_identical="
        f"{inspection['text_branch_comparison']['all_tensors_identical']}"
    )

    del sig_model, med_model
    gc.collect()

    per_class_df = pd.DataFrame({
        "class_name": CIFAR10_CLASSES,
        "total": sig_metrics["per_class_df"]["total"],
        "siglip384_acc": sig_metrics["per_class_df"]["accuracy"],
        "medsiglip448_acc": med_metrics["per_class_df"]["accuracy"],
        "delta_acc": med_metrics["per_class_df"]["accuracy"] - sig_metrics["per_class_df"]["accuracy"],
    })
    per_class_df.to_csv(out_dir / "cifar10_per_class.csv", index=False, encoding="utf-8")

    cifar_summary = {
        "num_samples": int(len(y_true_sig)),
        "prompt_template": "a photo of a {class}",
        "siglip384_top1_acc": sig_metrics["top1_accuracy"],
        "medsiglip448_top1_acc": med_metrics["top1_accuracy"],
        "delta_top1_acc": med_metrics["top1_accuracy"] - sig_metrics["top1_accuracy"],
    }
    with (out_dir / "cifar10_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(cifar_summary, f, indent=2, ensure_ascii=False, default=str)

    print(
        f"[DONE] CIFAR-10 Top-1 | SigLIP-384: {sig_metrics['top1_accuracy']*100:.2f}% "
        f"| MedSigLIP-448: {med_metrics['top1_accuracy']*100:.2f}% -> {out_dir}"
    )


if __name__ == "__main__":
    main()
