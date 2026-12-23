"""Kaggle #4: Đo chi phí suy luận (Latency, Throughput, Peak VRAM) trên cùng một GPU.

Cả hai mô hình chạy tuần tự trong cùng một phiên trên cuda:0, giải phóng triệt để VRAM giữa 2 lần đo
để đảm bảo đối chiếu công bằng với tỷ lệ ma trận chú ý lý thuyết 1,97x ở Chương 3.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.config import (  # noqa: E402
    MODEL_SPECS,
    OUTPUTS_DIR,
    SEED,
    TEXT_MAX_LENGTH,
    USE_AMP_FP16,
    get_nih_prompts,
)
from src.data import set_seed  # noqa: E402
from src.model_utils import (  # noqa: E402
    _extract_pooled_tensor,
    encode_texts,
    get_environment_info,
    load_siglip_checkpoint,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak_memory(device: torch.device) -> None:
    """Đặt lại thống kê đỉnh VRAM sau khi bộ cấp phát CUDA đã được khởi tạo."""
    if device.type == "cuda" and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def benchmark_single_model(
    model_key: str,
    batch_sizes: List[int],
    warmup: int,
    repeats: int,
    device: torch.device,
    use_amp_fp16: bool,
    hf_token: str | None,
) -> List[Dict]:
    """Đo load time, text encode time và latency/VRAM theo từng batch size."""
    spec = MODEL_SPECS[model_key]
    prompts = get_nih_prompts("prompt_v1")
    amp_enabled = bool(use_amp_fp16 and device.type == "cuda")

    if device.type == "cuda":
        torch.cuda.empty_cache()

    t0 = time.perf_counter()
    model, tokenizer, _ = load_siglip_checkpoint(spec.model_id, device, hf_token=hf_token)
    _sync(device)
    load_time_sec = time.perf_counter() - t0

    # Đo thời gian mã hóa 14 câu prompt (chạy một lần trong giai đoạn Online)
    _ = encode_texts(model, tokenizer, prompts, device)
    _sync(device)
    t_txt_start = time.perf_counter()
    for _ in range(5):
        _ = encode_texts(model, tokenizer, prompts, device)
        _sync(device)
    text_encode_ms = (time.perf_counter() - t_txt_start) * 1000.0 / 5.0

    rows: List[Dict] = []
    for bs in batch_sizes:
        dummy_images = torch.randn(bs, 3, spec.image_size, spec.image_size, device=device, dtype=torch.float32)

        _reset_peak_memory(device)

        try:
            with torch.inference_mode():
                # Warm-up loại bỏ chi phí biên dịch kernel lần đầu
                for _ in range(warmup):
                    if amp_enabled:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            _ = _extract_pooled_tensor(model.get_image_features(pixel_values=dummy_images))
                    else:
                        _ = _extract_pooled_tensor(model.get_image_features(pixel_values=dummy_images))
                _sync(device)

                latencies_ms: List[float] = []
                for _ in range(repeats):
                    t_s = time.perf_counter()
                    if amp_enabled:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            _ = _extract_pooled_tensor(model.get_image_features(pixel_values=dummy_images))
                    else:
                        _ = _extract_pooled_tensor(model.get_image_features(pixel_values=dummy_images))
                    _sync(device)
                    latencies_ms.append((time.perf_counter() - t_s) * 1000.0)

            mean_batch_ms = float(np.mean(latencies_ms))
            std_batch_ms = float(np.std(latencies_ms))
            peak_alloc_mb = (
                float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                if device.type == "cuda"
                else 0.0
            )
            peak_res_mb = (
                float(torch.cuda.max_memory_reserved(device) / (1024 ** 2))
                if device.type == "cuda"
                else 0.0
            )
            status = "ok"
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                mean_batch_ms = float("nan")
                std_batch_ms = float("nan")
                peak_alloc_mb = float("nan")
                peak_res_mb = float("nan")
                status = "oom"
                print(f"[WARN] OOM trên {model_key} với batch_size={bs}")
            else:
                raise
        finally:
            del dummy_images
            if device.type == "cuda":
                torch.cuda.empty_cache()

        rows.append({
            "model_key": model_key,
            "model_id": spec.model_id,
            "image_size": spec.image_size,
            "num_patches": spec.num_patches,
            "batch_size": bs,
            "status": status,
            "load_time_sec": round(load_time_sec, 3),
            "text_encode_14_prompts_ms": round(text_encode_ms, 3),
            "latency_ms_per_batch_mean": mean_batch_ms,
            "latency_ms_per_batch_std": std_batch_ms,
            "latency_ms_per_image": mean_batch_ms / bs if np.isfinite(mean_batch_ms) else float("nan"),
            "throughput_images_per_sec": (bs * 1000.0 / mean_batch_ms) if np.isfinite(mean_batch_ms) and mean_batch_ms > 0 else float("nan"),
            "peak_vram_allocated_mb": peak_alloc_mb,
            "peak_vram_reserved_mb": peak_res_mb,
        })

    # Giải phóng triệt để mô hình trước khi đo mô hình tiếp theo
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle #4: Benchmark inference cost")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUTS_DIR / "kaggle_04"))
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 8, 16, 32])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--use_amp_fp16", action="store_true", default=USE_AMP_FP16)
    parser.add_argument("--hf_token", type=str, default=None)
    args = parser.parse_args()

    set_seed(SEED)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Khởi tạo CUDA context và allocator trước khi gọi reset_peak_memory_stats
        torch.cuda.init()
        _ = torch.empty(1, device=device)
        torch.cuda.synchronize(device)

    print(f"[BENCH] Device: {device} | batch_sizes={args.batch_sizes} | AMP fp16={args.use_amp_fp16}")
    all_rows: List[Dict] = []
    for key in ("siglip384", "medsiglip448"):
        all_rows.extend(
            benchmark_single_model(
                model_key=key,
                batch_sizes=args.batch_sizes,
                warmup=args.warmup,
                repeats=args.repeats,
                device=device,
                use_amp_fp16=args.use_amp_fp16,
                hf_token=args.hf_token,
            )
        )

    bench_df = pd.DataFrame(all_rows)
    bench_df.to_csv(out_dir / "benchmark_cost.csv", index=False, encoding="utf-8")

    meta = {
        "environment": get_environment_info(),
        "batch_sizes": args.batch_sizes,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "text_max_length": TEXT_MAX_LENGTH,
        "use_amp_fp16": bool(args.use_amp_fp16),
    }
    with (out_dir / "benchmark_env.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)

    print(f"[DONE] Đã lưu kết quả benchmark -> {out_dir / 'benchmark_cost.csv'}")


if __name__ == "__main__":
    main()
