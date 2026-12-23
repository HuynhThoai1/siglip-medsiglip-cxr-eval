"""Kiểm thử tự động logic pipeline trên máy local (không cần GPU hoặc tải model HF)."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.config import CIFAR10_CLASSES, NIH_PATHOLOGIES, get_nih_prompts, save_prompts_json  # noqa: E402
from src.data import build_nih_splits, build_nih_stats_dataframe, encode_nih_labels  # noqa: E402
from src.metrics import (  # noqa: E402
    compute_multilabel_auroc,
    evaluate_cifar10,
    evaluate_multilabel_f1,
    find_optimal_thresholds,
    sigmoid_np,
)
from src.model_utils import _extract_pooled_tensor, _to_jsonable, compute_scores  # noqa: E402


def _load_script_module(script_name: str):
    script_path = CODE_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _create_synthetic_nih_dir(base: Path) -> tuple[Path, list[str]]:
    """Tạo dataset NIH giả lập có nhiều bệnh nhân và ảnh RGBA/Grayscale để test."""
    img_dir = base / "images_001" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    train_val_names = []
    test_names = []
    rng = np.random.default_rng(123)
    img_id = 0

    for pid in range(1, 26):
        n_imgs = 3
        for k in range(n_imgs):
            img_id += 1
            fname = f"{pid:08d}_{k:03d}.png"
            if k == 0:
                label = "No Finding"
            elif pid % 2 == 0:
                label = "Effusion|Pneumonia"
            else:
                label = NIH_PATHOLOGIES[pid % len(NIH_PATHOLOGIES)]
            rows.append({
                "Image Index": fname,
                "Finding Labels": label,
                "Patient ID": pid,
            })
            if pid <= 20:
                train_val_names.append(fname)
            else:
                test_names.append(fname)

            # Lưu vài ảnh PNG giả để test vẽ lưới định tính (trộn ảnh xám và ảnh RGBA)
            arr = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
            Image.fromarray(arr, mode="L").save(img_dir / fname)

    pd.DataFrame(rows).to_csv(base / "Data_Entry_2017.csv", index=False)
    (base / "train_val_list.txt").write_text("\n".join(train_val_names) + "\n", encoding="utf-8")
    (base / "test_list.txt").write_text("\n".join(test_names) + "\n", encoding="utf-8")
    return base, test_names


class TestPipelineLogic(unittest.TestCase):
    def test_nih_split_deterministic_and_no_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nih_dir, _ = _create_synthetic_nih_dir(tmp_path / "nih")
            proc_dir = tmp_path / "processed"

            s1 = build_nih_splits(nih_dir, val_patient_ratio=0.2, seed=42, save_processed_dir=proc_dir)
            s2 = build_nih_splits(nih_dir, val_patient_ratio=0.2, seed=42)

            self.assertEqual(s1["split_sha256"], s2["split_sha256"])
            val_patients = set(s1["val_df"]["Patient ID"].unique())
            test_patients = set(s1["test_df"]["Patient ID"].unique())
            self.assertEqual(len(val_patients & test_patients), 0)
            self.assertTrue((proc_dir / "nih_val_split.csv").is_file())
            self.assertTrue((proc_dir / "nih_test_split.csv").is_file())
            self.assertTrue((proc_dir / "nih_split_stats.json").is_file())
            self.assertTrue((proc_dir / "split_sha256.txt").is_file())

            # No Finding -> toàn 0, đa nhãn bật đúng 2 cột
            enc = encode_nih_labels(pd.Series(["No Finding", "Effusion|Pneumonia"]))
            self.assertEqual(int(enc[0].sum()), 0)
            self.assertEqual(int(enc[1].sum()), 2)
            self.assertEqual(enc[1, NIH_PATHOLOGIES.index("Effusion")], 1)
            self.assertEqual(enc[1, NIH_PATHOLOGIES.index("Pneumonia")], 1)

            stats_df = build_nih_stats_dataframe(s1["stats"])
            self.assertEqual(len(stats_df), 15)  # 14 bệnh lý + No Finding

            # Lưu và kiểm tra prompts.json
            prompts_path = save_prompts_json(proc_dir / "prompts.json")
            self.assertTrue(prompts_path.is_file())
            self.assertEqual(len(get_nih_prompts("prompt_v1")), 14)
            self.assertEqual(len(get_nih_prompts("prompt_v2")), 14)

    def test_compute_scores_and_invariance(self) -> None:
        rng = np.random.default_rng(7)
        z_i = rng.normal(size=(40, 16)).astype(np.float32)
        z_t = rng.normal(size=(5, 16)).astype(np.float32)
        z_i /= np.linalg.norm(z_i, axis=1, keepdims=True)
        z_t /= np.linalg.norm(z_t, axis=1, keepdims=True)

        s1, l1, p1 = compute_scores(z_i, z_t, logit_scale=np.log(10.0), logit_bias=-2.0)
        s2, l2, p2 = compute_scores(z_i, z_t, logit_scale=np.log(50.0), logit_bias=100.0)

        # Kiểm tra đúng công thức S, L, P và không tràn số với logit cực lớn
        np.testing.assert_allclose(s1, z_i @ z_t.T, atol=1e-6)
        np.testing.assert_allclose(l1, 10.0 * s1 - 2.0, atol=1e-5)
        np.testing.assert_allclose(p1, sigmoid_np(l1), atol=1e-6)
        self.assertTrue(np.all(np.isfinite(p2)))

        # Bất biến argmax và AUROC khi đổi t > 0 và b
        np.testing.assert_array_equal(np.argmax(l1, axis=1), np.argmax(l2, axis=1))
        y_bin = rng.integers(0, 2, size=40)
        self.assertAlmostEqual(
            roc_auc_score(y_bin, l1[:, 0]),
            roc_auc_score(y_bin, l2[:, 0]),
            places=10,
        )

    def test_find_optimal_thresholds_matches_bruteforce(self) -> None:
        rng = np.random.default_rng(99)
        y = rng.integers(0, 2, size=(60, 4))
        # Ép cột cuối chỉ có duy nhất 1 mẫu dương (lớp cực hiếm)
        y[:, 3] = 0
        y[12, 3] = 1
        logits = rng.normal(loc=-1.0, scale=1.5, size=(60, 4)) + y * 1.2

        kappa, tau, val_f1 = find_optimal_thresholds(logits, y)
        np.testing.assert_allclose(tau, sigmoid_np(kappa), atol=1e-12)

        for j in range(4):
            yt = y[:, j]
            sc = logits[:, j]
            best_f1_bf = -1.0
            for thr in np.unique(sc):
                yp = (sc >= thr).astype(int)
                tp = int(((yt == 1) & (yp == 1)).sum())
                fp = int(((yt == 0) & (yp == 1)).sum())
                fn = int(((yt == 1) & (yp == 0)).sum())
                f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
                if f1 > best_f1_bf:
                    best_f1_bf = f1
            self.assertAlmostEqual(float(val_f1[j]), best_f1_bf, places=10)

            # Kiểm tra evaluate_multilabel_f1 khớp hoàn toàn
            df_j, _ = evaluate_multilabel_f1(sc[:, None], yt[:, None], np.array([kappa[j]]), ["cls"])
            self.assertAlmostEqual(float(df_j["f1"].iloc[0]), best_f1_bf, places=10)

    def test_extract_pooled_tensor_v4_and_v5(self) -> None:
        t = torch.randn(4, 8)
        self.assertTrue(torch.equal(_extract_pooled_tensor(t), t))
        obj = types.SimpleNamespace(pooler_output=t)
        self.assertTrue(torch.equal(_extract_pooled_tensor(obj), t))
        tup = (torch.zeros(4, 2, 8), t)
        self.assertTrue(torch.equal(_extract_pooled_tensor(tup), t))

    def test_to_jsonable_handles_sizedict_like_object(self) -> None:
        class FakeSizeDict:
            __slots__ = ("height", "width")

            def __init__(self, height: int, width: int) -> None:
                self.height = height
                self.width = width

            def __repr__(self) -> str:
                return f"SizeDict(height={self.height}, width={self.width})"

        payload = {
            "size": FakeSizeDict(448, 448),
            "nested": {"arr": np.array([1, 2]), "val": np.float32(0.5), "path": Path("a/b")},
        }
        dumped = json.dumps(_to_jsonable(payload), ensure_ascii=False)
        loaded = json.loads(dumped)
        self.assertEqual(loaded["nested"]["arr"], [1, 2])
        self.assertAlmostEqual(loaded["nested"]["val"], 0.5, places=6)
        self.assertIn("448", loaded["size"])

    def test_analyze_and_export_end_to_end_smoke(self) -> None:
        step5 = _load_script_module("05_analyze_and_export.py")
        rng = np.random.default_rng(2026)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nih_dir, _ = _create_synthetic_nih_dir(tmp_path / "nih")
            splits = build_nih_splits(nih_dir, val_patient_ratio=0.2, seed=42)

            outputs = tmp_path / "outputs"
            assets = tmp_path / "report_assets"
            for name in ("kaggle_01", "kaggle_02", "kaggle_03", "kaggle_04"):
                (outputs / name).mkdir(parents=True, exist_ok=True)

            sha = splits["split_sha256"]
            val_y = splits["val_y"]
            test_y = splits["test_y"]
            n_val, n_test = len(val_y), len(test_y)
            d = 16

            # Kaggle #1 fake outputs
            build_nih_stats_dataframe(splits["stats"]).to_csv(outputs / "kaggle_01" / "nih_split_summary.csv", index=False)
            (outputs / "kaggle_01" / "split_sha256.txt").write_text(sha + "\n", encoding="utf-8")
            with (outputs / "kaggle_01" / "checkpoint_inspection.json").open("w", encoding="utf-8") as f:
                json.dump({
                    "tokenizer_exact_match_on_prompts": True,
                    "text_branch_comparison": {
                        "all_tensors_identical": False,
                        "num_exact_equal": 0,
                        "total_common_tensors": 100,
                        "mean_cosine_sim_text_embeds": 0.42,
                    },
                    "logit_params": {
                        "siglip384": {"logit_scale": 4.6, "temperature_inv": 99.48, "logit_bias": -12.0},
                        "medsiglip448": {"logit_scale": 4.5, "temperature_inv": 90.02, "logit_bias": -11.5},
                    },
                }, f)
            pd.DataFrame([{"parameter": "text_model.a", "is_exact_equal": False, "max_abs_diff": 0.1}]).to_csv(
                outputs / "kaggle_01" / "text_weight_diff.csv", index=False
            )
            c_y = rng.integers(0, 10, size=50)
            c_sig = rng.normal(size=(50, 10)).astype(np.float32)
            c_med = rng.normal(size=(50, 10)).astype(np.float32)
            np.save(outputs / "kaggle_01" / "cifar10_y_true.npy", c_y)
            np.save(outputs / "kaggle_01" / "cifar10_siglip384_logits.npy", c_sig)
            np.save(outputs / "kaggle_01" / "cifar10_medsiglip448_logits.npy", c_med)
            m_sig = evaluate_cifar10(c_sig, c_y, CIFAR10_CLASSES)
            m_med = evaluate_cifar10(c_med, c_y, CIFAR10_CLASSES)
            pd.DataFrame({
                "class_name": CIFAR10_CLASSES,
                "total": m_sig["per_class_df"]["total"],
                "siglip384_acc": m_sig["per_class_df"]["accuracy"],
                "medsiglip448_acc": m_med["per_class_df"]["accuracy"],
                "delta_acc": m_med["per_class_df"]["accuracy"] - m_sig["per_class_df"]["accuracy"],
            }).to_csv(outputs / "kaggle_01" / "cifar10_per_class.csv", index=False)
            with (outputs / "kaggle_01" / "cifar10_metrics.json").open("w", encoding="utf-8") as f:
                json.dump({
                    "num_samples": 50,
                    "siglip384_top1_acc": m_sig["top1_accuracy"],
                    "medsiglip448_top1_acc": m_med["top1_accuracy"],
                    "delta_top1_acc": m_med["top1_accuracy"] - m_sig["top1_accuracy"],
                }, f)

            # Kaggle #2 & #3 fake embeddings
            for kdir, key in ((outputs / "kaggle_02", "siglip384"), (outputs / "kaggle_03", "medsiglip448")):
                v_e = rng.normal(size=(n_val, d)).astype(np.float32)
                t_e = rng.normal(size=(n_test, d)).astype(np.float32)
                p1 = rng.normal(size=(14, d)).astype(np.float32)
                p2 = rng.normal(size=(14, d)).astype(np.float32)
                v_e /= np.linalg.norm(v_e, axis=1, keepdims=True)
                t_e /= np.linalg.norm(t_e, axis=1, keepdims=True)
                p1 /= np.linalg.norm(p1, axis=1, keepdims=True)
                p2 /= np.linalg.norm(p2, axis=1, keepdims=True)

                np.save(kdir / f"nih_{key}_val_emb.npy", v_e)
                np.save(kdir / f"nih_{key}_test_emb.npy", t_e)
                np.savez(
                    kdir / f"nih_{key}_text_emb.npz",
                    prompt_v1=p1,
                    prompt_v2=p2,
                    logit_scale=np.array(3.0, dtype=np.float32),
                    logit_bias=np.array(-1.0, dtype=np.float32),
                )
                np.save(kdir / "nih_val_y.npy", val_y)
                np.save(kdir / "nih_test_y.npy", test_y)
                splits["val_df"].to_csv(kdir / "nih_val_meta.csv", index=False)
                splits["test_df"].to_csv(kdir / "nih_test_meta.csv", index=False)
                with (kdir / f"nih_{key}_meta.json").open("w", encoding="utf-8") as f:
                    json.dump({"split_sha256": sha, "use_amp_fp16": False}, f)

            # Kaggle #4 fake benchmark
            pd.DataFrame([
                {"model_key": "siglip384", "batch_size": 1, "latency_ms_per_image": 12.0, "peak_vram_allocated_mb": 3600.0},
                {"model_key": "siglip384", "batch_size": 8, "latency_ms_per_image": 4.5, "peak_vram_allocated_mb": 4200.0},
                {"model_key": "medsiglip448", "batch_size": 1, "latency_ms_per_image": 19.0, "peak_vram_allocated_mb": 3900.0},
                {"model_key": "medsiglip448", "batch_size": 8, "latency_ms_per_image": 8.0, "peak_vram_allocated_mb": 5100.0},
            ]).to_csv(outputs / "kaggle_04" / "benchmark_cost.csv", index=False)
            with (outputs / "kaggle_04" / "benchmark_env.json").open("w", encoding="utf-8") as f:
                json.dump({"environment": {"gpu_name": "Tesla T4", "gpu_vram_gb": 15.0}}, f)

            # Run step 5 end-to-end
            step5.analyze_and_export(outputs, assets, nih_data_dir=nih_dir)

            expected_tables = [
                "nih_dataset_distribution.csv",
                "text_weight_diff.csv",
                "cifar10_per_class.csv",
                "nih_main_results_prompt_v1.csv",
                "nih_prompt_sensitivity.csv",
                "nih_threshold_ablation.csv",
                "nih_qualitative_cases.csv",
                "benchmark_cost.csv",
            ]
            for name in expected_tables:
                self.assertTrue((assets / "tables" / name).is_file(), f"Thiếu bảng: {name}")

            expected_figs = [
                "nih_label_distribution.png",
                "cifar10_per_class_accuracy.png",
                "cifar10_confusion_matrices.png",
                "nih_auroc_comparison_v1.png",
                "nih_prompt_sensitivity_delta_auroc.png",
                "nih_roc_curves.png",
                "nih_score_distributions_medsiglip.png",
                "nih_qualitative_grid.png",
                "benchmark_inference_cost.png",
            ]
            for name in expected_figs:
                self.assertTrue((assets / "figures" / name).is_file(), f"Thiếu biểu đồ: {name}")

            self.assertTrue((assets / "experiment_notes.md").is_file())

            # Kiểm tra fallback khi Kaggle #1 không có nih_split_summary.csv và split_sha256.txt
            orig_dist = pd.read_csv(assets / "tables" / "nih_dataset_distribution.csv")
            (outputs / "kaggle_01" / "nih_split_summary.csv").unlink()
            (outputs / "kaggle_01" / "split_sha256.txt").unlink()
            assets_fb = tmp_path / "report_assets_fallback"
            step5.analyze_and_export(outputs, assets_fb, nih_data_dir=nih_dir)
            fb_dist_path = assets_fb / "tables" / "nih_dataset_distribution.csv"
            fb_fig_path = assets_fb / "figures" / "nih_label_distribution.png"
            self.assertTrue(fb_dist_path.is_file())
            self.assertTrue(fb_fig_path.is_file())
            pd.testing.assert_frame_equal(orig_dist, pd.read_csv(fb_dist_path))
            fb_notes = (assets_fb / "experiment_notes.md").read_text(encoding="utf-8")
            self.assertIn("Tập Validation NIH:", fb_notes)
            self.assertIn("Tập Test NIH:", fb_notes)

            # Kiểm tra khôi phục split_sha256 khi NB #2/#3 bị lỗi json.dump nên thiếu *_meta.json
            (outputs / "kaggle_02" / "nih_siglip384_meta.json").unlink()
            (outputs / "kaggle_03" / "nih_medsiglip448_meta.json").unlink()
            assets_rec = tmp_path / "report_assets_recovered"
            step5.analyze_and_export(outputs, assets_rec, nih_data_dir=nih_dir)
            self.assertTrue((assets_rec / "tables" / "nih_main_results_prompt_v1.csv").is_file())
            rec_notes = (assets_rec / "experiment_notes.md").read_text(encoding="utf-8")
            self.assertIn(sha, rec_notes)

            # Kiểm tra khôi phục khi *_meta.json bị ghi cắt cụt do lỗi JSONDecodeError
            (outputs / "kaggle_02" / "nih_siglip384_meta.json").write_text('{"model_key": "siglip384", "size": ', encoding="utf-8")
            (outputs / "kaggle_03" / "nih_medsiglip448_meta.json").write_text('{"model_key": "medsiglip448"}', encoding="utf-8")
            assets_trunc = tmp_path / "report_assets_truncated"
            step5.analyze_and_export(outputs, assets_trunc, nih_data_dir=nih_dir)
            self.assertTrue((assets_trunc / "tables" / "nih_main_results_prompt_v1.csv").is_file())
            trunc_notes = (assets_trunc / "experiment_notes.md").read_text(encoding="utf-8")
            self.assertIn(sha, trunc_notes)

    def test_all_scripts_and_notebooks_valid(self) -> None:
        py_files = [
            *sorted((CODE_ROOT / "src").glob("*.py")),
            *sorted((CODE_ROOT / "scripts").glob("*.py")),
            *sorted((CODE_ROOT / "tests").glob("*.py")),
        ]
        self.assertGreaterEqual(len(py_files), 11)
        for py_path in py_files:
            source = py_path.read_text(encoding="utf-8")
            ast.parse(source, filename=str(py_path))

        nb_files = sorted((CODE_ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(nb_files), 5)
        for nb_path in nb_files:
            data = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(data.get("nbformat"), 4)
            self.assertIn("cells", data)
            self.assertGreaterEqual(len(data["cells"]), 3)


if __name__ == "__main__":
    unittest.main()
