"""Tiện ích nạp checkpoint SigLIP/MedSigLIP, trích xuất vector biểu diễn và tính điểm đối sánh.

Tất cả công thức đối sánh bám sát Phương trình (3.4) và Giải thuật 3.2 của Chương 3:
    S = Z_I @ Z_T^T        (cosine similarity)
    L = exp(lambda) * S + b (logit)
    P = sigmoid(L)         (điểm đối sánh)

Module đồng thời tương thích với cả `transformers` v4.x (trả về Tensor trực tiếp)
và `transformers` v5.x (trả về BaseModelOutputWithPooling).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from .config import (
    MODEL_SPECS,
    NIH_PATHOLOGIES,
    NIH_VAL_PATIENT_RATIO,
    RESIZE_METHOD,
    SEED,
    TEXT_MAX_LENGTH,
    USE_AMP_FP16,
    get_nih_prompts,
)
from .data import NIHImageDataset, build_nih_splits, index_nih_image_paths, set_seed


def resolve_hf_token(explicit_token: str | None = None) -> str | None:
    """Lấy Hugging Face token từ tham số dòng lệnh, biến môi trường hoặc Kaggle Secrets."""
    if explicit_token:
        return explicit_token.strip()
    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if env_token:
        return env_token.strip()
    # Thử đọc từ Kaggle Secrets nếu đang chạy trên môi trường Kaggle
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        secret = UserSecretsClient().get_secret("HF_TOKEN")
        if secret:
            return secret.strip()
    except Exception:
        pass
    return None


def _extract_pooled_tensor(output) -> torch.Tensor:
    """Chuẩn hóa đầu ra của get_image_features / get_text_features giữa transformers v4 và v5."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if isinstance(output, (tuple, list)) and len(output) >= 2:
        return output[1]
    raise TypeError(f"Không trích xuất được tensor đặc trưng từ kiểu đầu ra: {type(output)!r}")


def _l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Chuẩn hóa L2 theo chiều cuối cùng để đưa vectơ về độ dài đơn vị."""
    return x / x.norm(p=2, dim=-1, keepdim=True).clamp(min=eps)


def get_environment_info() -> Dict:
    """Ghi lại thông tin phần cứng và phiên bản thư viện để đưa vào Mục 4.1.2."""
    import transformers

    info: Dict = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "gpu_name": None,
        "gpu_vram_gb": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info


def _to_jsonable(obj: Any) -> Any:
    """Chuyển đệ quy các đối tượng cấu hình (SizeDict, namedtuple, numpy, Path...) sang kiểu JSON chuẩn."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if hasattr(obj, "_asdict") and callable(obj._asdict):
        return {str(k): _to_jsonable(v) for k, v in obj._asdict().items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        try:
            return _to_jsonable(obj.to_dict())
        except Exception:
            pass
    try:
        attrs = vars(obj)
        if attrs:
            return {str(k): _to_jsonable(v) for k, v in attrs.items() if not str(k).startswith("_")}
    except TypeError:
        pass
    return str(obj)


def load_siglip_checkpoint(
    model_id: str,
    device: torch.device,
    hf_token: str | None = None,
) -> Tuple[AutoModel, AutoTokenizer, Dict]:
    """Nạp checkpoint ở độ chính xác gốc float32, bật chế độ eval và đóng băng trọng số."""
    token = resolve_hf_token(hf_token)
    try:
        model = AutoModel.from_pretrained(model_id, token=token, dtype=torch.float32)
    except TypeError:
        # Tương thích transformers v4.x cũ chưa hỗ trợ tham số dtype
        model = AutoModel.from_pretrained(model_id, token=token, torch_dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)

    # Đọc cấu hình bộ xử lý ảnh để lưu vết kiểm toán (không dùng trực tiếp vì nhóm thống nhất resize)
    processor_info: Dict = {}
    try:
        processor = AutoImageProcessor.from_pretrained(model_id, token=token)
        processor_info = _to_jsonable({
            "image_mean": list(getattr(processor, "image_mean", [])),
            "image_std": list(getattr(processor, "image_std", [])),
            "size": getattr(processor, "size", None),
            "resample": str(getattr(processor, "resample", None)),
            "do_resize": getattr(processor, "do_resize", None),
            "do_rescale": getattr(processor, "do_rescale", None),
            "do_normalize": getattr(processor, "do_normalize", None),
        })
    except Exception as exc:
        processor_info = {"error": str(exc)}

    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, tokenizer, processor_info


def encode_texts(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    prompts: List[str],
    device: torch.device,
) -> Dict:
    """Mã hóa C câu mô tả lớp (đệm cố định 64 vị trí), chuẩn hóa L2 và đọc (lambda, t, b)."""
    encoded = tokenizer(
        prompts,
        padding="max_length",       # Bắt buộc theo Mục 3.6.3 (trạng thái ở vị trí 64)
        max_length=TEXT_MAX_LENGTH,
        truncation=True,
        return_tensors="pt",
    )
    model_inputs = {
        "input_ids": encoded["input_ids"].to(device),
    }
    if "attention_mask" in encoded:
        model_inputs["attention_mask"] = encoded["attention_mask"].to(device)

    with torch.inference_mode():
        raw_out = model.get_text_features(**model_inputs)
        text_feats = _extract_pooled_tensor(raw_out).float()
        text_embeds = _l2_normalize(text_feats).cpu().numpy().astype(np.float32)

    logit_scale = float(model.logit_scale.detach().cpu().float().item())
    logit_bias = float(model.logit_bias.detach().cpu().float().item())
    return {
        "text_embeds": text_embeds,
        "logit_scale": logit_scale,
        "temperature_inv": float(np.exp(logit_scale)),
        "logit_bias": logit_bias,
        "token_ids": encoded["input_ids"].cpu().tolist(),
    }


def extract_image_embeddings(
    model: AutoModel,
    dataloader: DataLoader,
    device: torch.device,
    use_amp_fp16: bool = USE_AMP_FP16,
    desc: str = "Extracting image embeddings",
) -> np.ndarray:
    """Chạy nhánh ảnh một lần để lấy ma trận Z_I đã chuẩn hóa L2 (N, d) ở float32."""
    chunks: List[np.ndarray] = []
    amp_enabled = bool(use_amp_fp16 and device.type == "cuda")

    with torch.inference_mode():
        for pixel_values, _ in tqdm(dataloader, desc=desc, leave=True):
            pixel_values = pixel_values.to(device, non_blocking=True)
            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    raw_out = model.get_image_features(pixel_values=pixel_values)
            else:
                raw_out = model.get_image_features(pixel_values=pixel_values)

            # Luôn ép float32 trước bước chuẩn hóa L2 để đảm bảo độ chính xác số học
            feats = _extract_pooled_tensor(raw_out).float()
            embeds = _l2_normalize(feats).cpu().numpy().astype(np.float32)
            chunks.append(embeds)

    return np.concatenate(chunks, axis=0)


def compute_scores(
    image_embeds: np.ndarray,
    text_embeds: np.ndarray,
    logit_scale: float,
    logit_bias: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tính S, L, P theo Phương trình (3.4) Chương 3 trên CPU với độ ổn định số học cao."""
    z_i = np.asarray(image_embeds, dtype=np.float32)
    z_t = np.asarray(text_embeds, dtype=np.float32)
    t_inv = float(np.exp(logit_scale))

    cosine = z_i @ z_t.T                                  # S = Z_I Z_T^T
    logits = cosine * t_inv + float(logit_bias)           # L = t * S + b
    clipped = np.clip(logits, -88.0, 88.0)                # Tránh tràn exp() trên float32
    probs = (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)  # P = sigmoid(L)
    return cosine.astype(np.float32), logits.astype(np.float32), probs


def _config_summary(model: AutoModel) -> Dict:
    """Trích xuất các trường kiến trúc cốt lõi để đối chiếu giữa hai checkpoint."""
    cfg = model.config.to_dict()
    vision = cfg.get("vision_config", {})
    text = cfg.get("text_config", {})
    return {
        "model_type": cfg.get("model_type"),
        "vision": {
            "hidden_size": vision.get("hidden_size"),
            "intermediate_size": vision.get("intermediate_size"),
            "num_hidden_layers": vision.get("num_hidden_layers"),
            "num_attention_heads": vision.get("num_attention_heads"),
            "image_size": vision.get("image_size"),
            "patch_size": vision.get("patch_size"),
            "num_channels": vision.get("num_channels"),
        },
        "text": {
            "hidden_size": text.get("hidden_size"),
            "intermediate_size": text.get("intermediate_size"),
            "num_hidden_layers": text.get("num_hidden_layers"),
            "num_attention_heads": text.get("num_attention_heads"),
            "max_position_embeddings": text.get("max_position_embeddings"),
            "vocab_size": text.get("vocab_size"),
            "projection_size": text.get("projection_size"),
        },
    }


def compare_checkpoints_text_branch(
    siglip_model: AutoModel,
    siglip_tok: AutoTokenizer,
    med_model: AutoModel,
    med_tok: AutoTokenizer,
    prompts: List[str],
    device: torch.device,
) -> Tuple[Dict, pd.DataFrame]:
    """Đối chiếu cấu hình, tokenizer, (lambda, t, b) và từng tensor nhánh văn bản (Mục 3.5.5)."""
    sig_text_out = encode_texts(siglip_model, siglip_tok, prompts, device)
    med_text_out = encode_texts(med_model, med_tok, prompts, device)

    token_ids_exact_match = sig_text_out["token_ids"] == med_text_out["token_ids"]

    # So sánh từng cặp tensor tham số của nhánh văn bản (text_model.*)
    sig_params = {
        k: v.detach().cpu().float()
        for k, v in siglip_model.named_parameters()
        if k.startswith("text_model.")
    }
    med_params = {
        k: v.detach().cpu().float()
        for k, v in med_model.named_parameters()
        if k.startswith("text_model.")
    }

    rows = []
    only_siglip = sorted(set(sig_params) - set(med_params))
    only_medsiglip = sorted(set(med_params) - set(sig_params))
    common_keys = sorted(set(sig_params) & set(med_params))

    for key in common_keys:
        a = sig_params[key]
        b = med_params[key]
        same_shape = list(a.shape) == list(b.shape)
        if same_shape:
            diff = a - b
            max_abs = float(diff.abs().max().item())
            mean_abs = float(diff.abs().mean().item())
            norm_a = float(a.norm().item())
            norm_b = float(b.norm().item())
            l2_rel = float(diff.norm().item() / max(norm_a, 1e-12))
            denom = max(norm_a * norm_b, 1e-12)
            cos_sim = float(torch.dot(a.flatten(), b.flatten()).item() / denom)
            exact_eq = bool(torch.equal(a, b))
        else:
            max_abs = float("nan")
            mean_abs = float("nan")
            l2_rel = float("nan")
            cos_sim = float("nan")
            exact_eq = False

        rows.append({
            "parameter": key,
            "shape_siglip": str(list(a.shape)),
            "shape_medsiglip": str(list(b.shape)),
            "same_shape": same_shape,
            "is_exact_equal": exact_eq,
            "max_abs_diff": max_abs,
            "mean_abs_diff": mean_abs,
            "l2_rel_diff": l2_rel,
            "cosine_sim": cos_sim,
        })

    diff_df = pd.DataFrame(rows)
    # Cosine similarity giữa hai vector Z_T đầu ra trên cùng từng prompt
    prompt_cos = (sig_text_out["text_embeds"] * med_text_out["text_embeds"]).sum(axis=1)

    num_exact = int(diff_df["is_exact_equal"].sum()) if not diff_df.empty else 0
    num_same_shape = int(diff_df["same_shape"].sum()) if not diff_df.empty else 0

    summary = {
        "configs": {
            "siglip384": _config_summary(siglip_model),
            "medsiglip448": _config_summary(med_model),
        },
        "logit_params": {
            "siglip384": {
                "logit_scale": sig_text_out["logit_scale"],
                "temperature_inv": sig_text_out["temperature_inv"],
                "logit_bias": sig_text_out["logit_bias"],
            },
            "medsiglip448": {
                "logit_scale": med_text_out["logit_scale"],
                "temperature_inv": med_text_out["temperature_inv"],
                "logit_bias": med_text_out["logit_bias"],
            },
        },
        "tokenizer_exact_match_on_prompts": bool(token_ids_exact_match),
        "text_branch_comparison": {
            "total_common_tensors": len(common_keys),
            "tensors_only_in_siglip": only_siglip,
            "tensors_only_in_medsiglip": only_medsiglip,
            "num_same_shape": num_same_shape,
            "num_exact_equal": num_exact,
            "all_tensors_identical": bool(
                len(only_siglip) == 0
                and len(only_medsiglip) == 0
                and num_exact == len(common_keys)
            ),
            "max_abs_diff_overall": float(diff_df["max_abs_diff"].max()) if num_same_shape else None,
            "median_cosine_sim_weights": float(diff_df["cosine_sim"].median()) if num_same_shape else None,
            "mean_cosine_sim_text_embeds": float(prompt_cos.mean()),
            "min_cosine_sim_text_embeds": float(prompt_cos.min()),
            "max_cosine_sim_text_embeds": float(prompt_cos.max()),
        },
    }
    return summary, diff_df


def run_nih_extraction(
    model_key: str,
    nih_data_dir: Path,
    output_dir: Path,
    batch_size: int = 32,
    num_workers: int = 2,
    val_patient_ratio: float = NIH_VAL_PATIENT_RATIO,
    seed: int = SEED,
    max_samples: int | None = None,
    use_amp_fp16: bool = USE_AMP_FP16,
    hf_token: str | None = None,
) -> Path:
    """Quy trình trích xuất embedding ảnh (Val + Test NIH) và text (Prompt 1 & 2) dùng chung.

    Dùng chung cho script 02 (SigLIP-384) và script 03 (MedSigLIP-448) để tránh lặp code.
    """
    set_seed(seed)
    spec = MODEL_SPECS[model_key]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"[{model_key}] Device: {device} | Model: {spec.model_id} | AMP fp16: {use_amp_fp16}")
    t_start = time.perf_counter()

    splits = build_nih_splits(
        data_dir=nih_data_dir,
        val_patient_ratio=val_patient_ratio,
        seed=seed,
    )
    val_df = splits["val_df"]
    test_df = splits["test_df"]
    val_y = splits["val_y"]
    test_y = splits["test_y"]

    if max_samples is not None:
        val_df = val_df.iloc[:max_samples].reset_index(drop=True)
        test_df = test_df.iloc[:max_samples].reset_index(drop=True)
        val_y = val_y[:max_samples]
        test_y = test_y[:max_samples]
        print(f"[{model_key}] Chế độ thử nhanh: giới hạn {max_samples} ảnh/tập.")

    image_paths = index_nih_image_paths(nih_data_dir)
    model, tokenizer, processor_info = load_siglip_checkpoint(spec.model_id, device, hf_token=hf_token)

    # Mã hóa sẵn cả 2 bộ prompt cố định (chạy một lần duy nhất)
    t_v1 = encode_texts(model, tokenizer, get_nih_prompts("prompt_v1"), device)
    t_v2 = encode_texts(model, tokenizer, get_nih_prompts("prompt_v2"), device)

    np.savez(
        output_dir / f"nih_{model_key}_text_emb.npz",
        prompt_v1=t_v1["text_embeds"],
        prompt_v2=t_v2["text_embeds"],
        logit_scale=np.array(t_v1["logit_scale"], dtype=np.float32),
        logit_bias=np.array(t_v1["logit_bias"], dtype=np.float32),
        pathologies=np.array(NIH_PATHOLOGIES),
    )

    val_ds = NIHImageDataset(val_df["Image Index"].tolist(), image_paths, spec.image_size)
    test_ds = NIHImageDataset(test_df["Image Index"].tolist(), image_paths, spec.image_size)
    pin = device.type == "cuda"

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    val_emb = extract_image_embeddings(model, val_loader, device, use_amp_fp16=use_amp_fp16, desc=f"{model_key} VAL")
    test_emb = extract_image_embeddings(model, test_loader, device, use_amp_fp16=use_amp_fp16, desc=f"{model_key} TEST")

    np.save(output_dir / f"nih_{model_key}_val_emb.npy", val_emb)
    np.save(output_dir / f"nih_{model_key}_test_emb.npy", test_emb)
    np.save(output_dir / "nih_val_y.npy", val_y)
    np.save(output_dir / "nih_test_y.npy", test_y)
    val_df.to_csv(output_dir / "nih_val_meta.csv", index=False, encoding="utf-8")
    test_df.to_csv(output_dir / "nih_test_meta.csv", index=False, encoding="utf-8")

    elapsed = round(time.perf_counter() - t_start, 2)
    meta = {
        "model_key": model_key,
        "model_id": spec.model_id,
        "image_size": spec.image_size,
        "num_patches": spec.num_patches,
        "resize_method": RESIZE_METHOD,
        "text_max_length": TEXT_MAX_LENGTH,
        "use_amp_fp16": bool(use_amp_fp16),
        "batch_size": int(batch_size),
        "max_samples": max_samples,
        "split_sha256": splits["split_sha256"],
        "num_val_saved": int(len(val_emb)),
        "num_test_saved": int(len(test_emb)),
        "logit_scale": t_v1["logit_scale"],
        "temperature_inv": t_v1["temperature_inv"],
        "logit_bias": t_v1["logit_bias"],
        "elapsed_seconds": elapsed,
        "processor_config": processor_info,
        "environment": get_environment_info(),
    }
    with (output_dir / f"nih_{model_key}_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)

    print(f"[{model_key}] Hoàn tất trong {elapsed:.1f}s -> {output_dir}")
    return output_dir
