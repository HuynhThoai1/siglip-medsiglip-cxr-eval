"""Kaggle #3: Trích xuất embedding ảnh (Val + Test NIH) và text (Prompt 1 & 2) cho MedSigLIP-448."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.config import OUTPUTS_DIR, SEED, USE_AMP_FP16, resolve_nih_data_dir  # noqa: E402
from src.model_utils import run_nih_extraction  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle #3: Extract NIH embeddings (MedSigLIP-448)")
    parser.add_argument("--nih_data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=str(OUTPUTS_DIR / "kaggle_03"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_samples", type=int, default=None, help="Giới hạn số ảnh để smoke test nhanh")
    parser.add_argument("--use_amp_fp16", action="store_true", default=USE_AMP_FP16)
    parser.add_argument("--hf_token", type=str, default=None)
    args = parser.parse_args()

    run_nih_extraction(
        model_key="medsiglip448",
        nih_data_dir=resolve_nih_data_dir(args.nih_data_dir),
        output_dir=Path(args.output_dir),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=SEED,
        max_samples=args.max_samples,
        use_amp_fp16=args.use_amp_fp16,
        hf_token=args.hf_token,
    )


if __name__ == "__main__":
    main()
