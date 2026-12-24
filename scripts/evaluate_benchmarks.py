"""Reproducible benchmark evaluation, demo-pair export, and manifest generation.

Evaluates:
  - BigEarthNet (held-out `test` split in datasets/bigearthnet_subset/) using models/optical_sar_fusion.pt
  - RSVQA-LR (datasets/rsvqa_lr/) when --eval-rsvqa is passed (requires Salesforce/blip-vqa-base)
  - CDVQA (datasets/cdvqa/) when External_images/CDVQA images are present locally
  - VRSBench (datasets/vrsbench/) when VRSBench images are present locally

Missing image assets are always reported honestly as blocked rather than fabricated.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _report_path(path: Path) -> str:
    """Return a repository-relative artifact path when possible."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name

from agent.tools.model_cache import load_clip_model
from agent.tools.paired_image import (
    DEFAULT_FUSION_METRICS_PATH,
    OpticalSARFusion,
    load_fusion_checkpoint,
    load_per_class_thresholds,
    run_optical_sar_fusion,
)
from preprocessing.image_io import _scale_band, normalize_sar_band
from scripts.train_optical_sar import LMDBBigEarthNetDataset, _compute_multilabel_metrics, evaluate_model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_demo_samples(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Export 3 aligned change pairs and 3 held-out Optical+SAR pairs into samples/."""
    change_dir = repo_root / "samples" / "change_pair"
    fusion_dir = repo_root / "samples" / "optical_sar_pair"
    change_dir.mkdir(parents=True, exist_ok=True)
    fusion_dir.mkdir(parents=True, exist_ok=True)

    teo_dir = repo_root / "datasets" / "cdvqa" / "eval" / "TEOChatlas_images"
    change_sources = [
        (
            "pair_01",
            teo_dir / "S2Looking" / "1011_11_1.png",
            teo_dir / "S2Looking" / "1011_11_2.png",
            "S2Looking bi-temporal optical pair 1011_11",
        ),
        (
            "pair_02",
            teo_dir / "S2Looking" / "1023_13_1.png",
            teo_dir / "S2Looking" / "1023_13_2.png",
            "S2Looking bi-temporal optical pair 1023_13",
        ),
        (
            "pair_03",
            teo_dir / "xBD" / "guatemala-volcano_00000003_pre_disaster_top_left_bottom_left.png",
            teo_dir / "xBD" / "guatemala-volcano_00000003_post_disaster_top_left_bottom_left.png",
            "xBD Guatemala volcano pre/post disaster pair",
        ),
    ]
    exported_change: list[dict[str, str]] = []
    for name, src_a, src_b, desc in change_sources:
        dst_a = change_dir / f"{name}_before.png"
        dst_b = change_dir / f"{name}_after.png"
        shutil.copy2(src_a, dst_a)
        shutil.copy2(src_b, dst_b)
        exported_change.append(
            {
                "id": name,
                "description": desc,
                "before": str(dst_a.relative_to(repo_root).as_posix()),
                "after": str(dst_b.relative_to(repo_root).as_posix()),
                "source_before": str(src_a.relative_to(repo_root).as_posix()),
                "source_after": str(src_b.relative_to(repo_root).as_posix()),
            }
        )

    import lmdb
    import pandas as pd
    import rasterio
    from safetensors.numpy import load as safetensor_load

    ben_dir = repo_root / "datasets" / "bigearthnet_subset"
    df = pd.read_parquet(ben_dir / "metadata_lithuania_summer.parquet")
    test_df = df[df["split"] == "test"]
    wanted_ids = [
        "S2B_MSIL2A_20170808T094029_N9999_R036_T35ULA_23_32",  # Urban fabric / Mixed forest
        "S2B_MSIL2A_20170808T094029_N9999_R036_T35ULA_23_24",  # Coniferous forest / Arable land
        "S2B_MSIL2A_20170808T094029_N9999_R036_T35ULA_23_35",  # Inland waters / Broad-leaved forest
    ]
    env = lmdb.open(str(ben_dir / "BENv2_lithuania_summer.lmdb"), readonly=True, lock=False)
    exported_fusion: list[dict[str, Any]] = []

    with env.begin(write=False) as txn:
        for idx, patch_id in enumerate(wanted_ids, start=1):
            row = test_df[test_df["patch_id"] == patch_id].iloc[0]
            s1_name = str(row["s1_name"])
            s2 = safetensor_load(txn.get(patch_id.encode("utf-8")))
            s1 = safetensor_load(txn.get(s1_name.encode("utf-8")))

            vv = np.asarray(s1["VV"] if "VV" in s1 else next(iter(s1.values())), dtype=np.float32)
            if idx < 3:
                rgb = np.stack([_scale_band(s2["B04"]), _scale_band(s2["B03"]), _scale_band(s2["B02"])], axis=-1)
                sar_u8 = normalize_sar_band(vv)
                sar_rgb = np.stack([sar_u8, sar_u8, sar_u8], axis=-1)
                opt_path = fusion_dir / f"pair_0{idx}_optical.png"
                sar_path = fusion_dir / f"pair_0{idx}_sar.png"
                Image.fromarray(rgb, mode="RGB").save(opt_path)
                Image.fromarray(sar_rgb, mode="RGB").save(sar_path)
            else:
                # Save pair 3 as GeoTIFFs (3-band uint16 optical + 1-band float32 SAR) to showcase Task 1 GeoTIFF I/O
                opt_stack = np.stack([s2["B04"], s2["B03"], s2["B02"]], axis=0).astype(np.uint16)
                opt_path = fusion_dir / f"pair_0{idx}_optical.tif"
                sar_path = fusion_dir / f"pair_0{idx}_sar.tif"
                with rasterio.open(
                    opt_path,
                    "w",
                    driver="GTiff",
                    height=opt_stack.shape[1],
                    width=opt_stack.shape[2],
                    count=3,
                    dtype="uint16",
                ) as dst:
                    dst.write(opt_stack)
                    dst.update_tags(SENSOR="SENTINEL-2", PATCH_ID=patch_id)
                with rasterio.open(
                    sar_path,
                    "w",
                    driver="GTiff",
                    height=vv.shape[0],
                    width=vv.shape[1],
                    count=1,
                    dtype="float32",
                ) as dst:
                    dst.write(vv[None, ...])
                    dst.update_tags(SENSOR="SENTINEL-1", POLARIZATION="VV", S1_NAME=s1_name)

            exported_fusion.append(
                {
                    "id": f"pair_0{idx}",
                    "split": "test",
                    "patch_id": patch_id,
                    "s1_name": s1_name,
                    "labels": [str(x) for x in row["labels"]],
                    "optical": str(opt_path.relative_to(repo_root).as_posix()),
                    "sar": str(sar_path.relative_to(repo_root).as_posix()),
                }
            )

    manifest = {"change_pair": exported_change, "optical_sar_pair": exported_fusion}
    (repo_root / "samples" / "samples_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def compute_multilabel_threshold_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    thresholds: float | Sequence[float] | np.ndarray = 0.5,
) -> dict[str, float]:
    """Compute multi-label accuracy, exact match, F1, precision, recall, and mAP."""
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

    thr = np.asarray(thresholds, dtype=np.float32)
    preds = (probs >= thr).astype(np.int32)
    y_true = (targets >= 0.5).astype(np.int32)

    aps: list[float] = []
    for col in range(y_true.shape[1]):
        if 0 < y_true[:, col].sum() < y_true.shape[0]:
            aps.append(float(average_precision_score(y_true[:, col], probs[:, col])))

    return {
        "label_accuracy": float((preds == y_true).mean()),
        "exact_match_accuracy": float((preds == y_true).all(axis=1).mean()),
        "micro_f1": float(f1_score(y_true, preds, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "micro_precision": float(precision_score(y_true, preds, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, preds, average="micro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, preds, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, preds, average="macro", zero_division=0)),
        "map": float(np.mean(aps)) if aps else 0.0,
    }


def tune_per_class_thresholds(
    probs: np.ndarray,
    targets: np.ndarray,
    class_names: Sequence[str],
    *,
    default_threshold: float = 0.5,
    min_threshold: float = 0.10,
    max_threshold: float = 0.90,
    num_steps: int = 81,
    min_positives: int = 5,
    precision_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Tune validation per-class thresholds to boost F1/exact-match without hurting precision.

    For each class with at least ``min_positives`` validation examples:
      - Candidate thresholds must keep per-class precision >= baseline precision
        (within ``precision_tolerance``).
      - When lowering a threshold adds positive predictions, the marginal
        precision of those added predictions must meet or exceed the baseline
        global micro-precision so global precision never degrades.
      - Among eligible thresholds, select the highest F1 (breaking ties by
        proximity to ``default_threshold``).
    """
    from sklearn.metrics import precision_score

    probs_arr = np.asarray(probs, dtype=np.float32)
    y_true = (np.asarray(targets) >= 0.5).astype(np.int32)
    if probs_arr.shape != y_true.shape:
        raise ValueError(f"probs shape {probs_arr.shape} does not match targets shape {y_true.shape}.")
    if probs_arr.shape[1] != len(class_names):
        raise ValueError(
            f"Expected {len(class_names)} class columns, got {probs_arr.shape[1]}."
        )

    baseline_preds = (probs_arr >= default_threshold).astype(np.int32)
    base_micro_prec = float(precision_score(y_true, baseline_preds, average="micro", zero_division=0))
    baseline_metrics = compute_multilabel_threshold_metrics(probs_arr, y_true, default_threshold)

    grid = np.linspace(min_threshold, max_threshold, num_steps)
    tuned = np.full(len(class_names), float(default_threshold), dtype=np.float32)
    per_class_stats: dict[str, dict[str, Any]] = {}

    for col, name in enumerate(class_names):
        yt = y_true[:, col]
        n_pos = int(yt.sum())
        pc = probs_arr[:, col]
        yp0 = baseline_preds[:, col]
        tp0 = int((yp0 & yt).sum())
        fp0 = int((yp0 & (1 - yt)).sum())
        fn0 = int(((1 - yp0) & yt).sum())
        prec0 = tp0 / (tp0 + fp0) if (tp0 + fp0) > 0 else 0.0
        rec0 = tp0 / (tp0 + fn0) if (tp0 + fn0) > 0 else 0.0
        f1_0 = (2.0 * tp0 / (2.0 * tp0 + fp0 + fn0)) if (2 * tp0 + fp0 + fn0) > 0 else 0.0

        best_t = float(default_threshold)
        best_f1 = f1_0
        best_prec = prec0
        best_rec = rec0

        if n_pos >= min_positives:
            for raw_t in grid:
                t = float(raw_t)
                yp = (pc >= t).astype(np.int32)
                tp = int((yp & yt).sum())
                fp = int((yp & (1 - yt)).sum())
                fn = int(((1 - yp) & yt).sum())
                if tp == 0:
                    continue
                prec = tp / (tp + fp)
                rec = tp / (tp + fn)
                f1 = 2.0 * tp / (2.0 * tp + fp + fn)
                # Guard per-class precision against regression.
                if (tp0 + fp0) > 0 and prec + 1e-12 < prec0 - precision_tolerance:
                    continue
                # Guard global micro-precision when adding predictions (avoids Simpson's paradox).
                delta_tp = tp - tp0
                delta_fp = fp - fp0
                if delta_tp + delta_fp > 0:
                    marginal_prec = delta_tp / (delta_tp + delta_fp)
                    if marginal_prec + 1e-12 < base_micro_prec - precision_tolerance:
                        continue
                if f1 > best_f1 + 1e-6 or (
                    abs(f1 - best_f1) <= 1e-6
                    and abs(t - default_threshold) < abs(best_t - default_threshold)
                ):
                    best_t = t
                    best_f1 = f1
                    best_prec = prec
                    best_rec = rec

        tuned[col] = best_t
        per_class_stats[str(name)] = {
            "val_positives": n_pos,
            "threshold": round(best_t, 4),
            "baseline_precision": round(prec0, 5),
            "baseline_recall": round(rec0, 5),
            "baseline_f1": round(f1_0, 5),
            "tuned_precision": round(best_prec, 5),
            "tuned_recall": round(best_rec, 5),
            "tuned_f1": round(best_f1, 5),
        }

    tuned_metrics = compute_multilabel_threshold_metrics(probs_arr, y_true, tuned)
    return {
        "per_class_thresholds": {
            str(name): round(float(val), 4) for name, val in zip(class_names, tuned)
        },
        "default_threshold": float(default_threshold),
        "min_positives": int(min_positives),
        "precision_tolerance": float(precision_tolerance),
        "baseline_val": baseline_metrics,
        "tuned_val": tuned_metrics,
        "per_class_stats": per_class_stats,
    }


def collect_fusion_predictions(
    checkpoint_path: Path,
    dataset_dir: Path,
    *,
    split: str = "validation",
    max_samples: int | None = None,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Run OpticalSARFusion inference over a BigEarthNet split and return probabilities and targets."""
    import pandas as pd
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    # weights_only=True + schema/allowlist validation (see paired_image).
    ckpt = load_fusion_checkpoint(checkpoint_path)
    class_names = ckpt["class_names"]
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    df = pd.read_parquet(dataset_dir / "metadata_lithuania_summer.parquet")
    split_df = df[df["split"] == split]
    if max_samples is not None and len(split_df) > max_samples:
        split_df = split_df.sample(n=max_samples, random_state=42)

    rows: list[tuple[str, str, np.ndarray]] = []
    for _, rec in split_df.iterrows():
        vec = np.zeros(len(class_names), dtype=np.float32)
        for lbl in rec["labels"]:
            if str(lbl) in class_to_idx:
                vec[class_to_idx[str(lbl)]] = 1.0
        rows.append((str(rec["patch_id"]), str(rec["s1_name"]), vec))

    ds = LMDBBigEarthNetDataset(dataset_dir / "BENv2_lithuania_summer.lmdb", rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    if ckpt["clip_vision_config"] is not None:
        vision_cfg = CLIPVisionConfig(**ckpt["clip_vision_config"])
        model = OpticalSARFusion(
            num_classes=len(class_names),
            clip_model_id=ckpt["clip_model_name"],
            hidden_dim=ckpt["hidden_dim"],
            dropout=ckpt["dropout"],
            optical_encoder=CLIPVisionModelWithProjection(vision_cfg),
            sar_encoder=CLIPVisionModelWithProjection(vision_cfg),
        )
    else:
        model = OpticalSARFusion(
            num_classes=len(class_names),
            clip_model_id=ckpt["clip_model_name"],
            hidden_dim=ckpt["hidden_dim"],
            dropout=ckpt["dropout"],
        )
    model.load_state_dict(ckpt["model_state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    criterion = torch.nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_items = 0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    with torch.inference_mode():
        for opt_x, sar_x, targets in loader:
            opt_x = opt_x.to(device, non_blocking=True)
            sar_x = sar_x.to(device, non_blocking=True)
            targets_dev = targets.to(device, non_blocking=True)
            logits = model(opt_x, sar_x)
            loss = criterion(logits, targets_dev)
            bs = int(targets.shape[0])
            total_loss += float(loss.item()) * bs
            total_items += bs
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_targets.append(targets.numpy())

    ckpt_info = dict(ckpt)
    ckpt_info["eval_loss"] = total_loss / max(total_items, 1)
    return np.concatenate(all_probs, axis=0), np.concatenate(all_targets, axis=0), class_names, ckpt_info


def tune_bigearthnet_thresholds(
    checkpoint_path: Path,
    dataset_dir: Path,
    *,
    metrics_path: Path = DEFAULT_FUSION_METRICS_PATH,
    max_samples: int | None = None,
    batch_size: int = 64,
    min_positives: int = 5,
    precision_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Tune per-class thresholds on the BigEarthNet validation split and save to metrics JSON."""
    probs, targets, class_names, ckpt = collect_fusion_predictions(
        checkpoint_path,
        dataset_dir,
        split="validation",
        max_samples=max_samples,
        batch_size=batch_size,
    )
    tuning = tune_per_class_thresholds(
        probs,
        targets,
        class_names,
        default_threshold=float(ckpt["threshold"]),
        min_positives=min_positives,
        precision_tolerance=precision_tolerance,
    )
    tuning["split"] = "validation"
    tuning["num_samples"] = int(probs.shape[0])

    existing: dict[str, Any] = {}
    if metrics_path.is_file():
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))
    existing["per_class_thresholds"] = tuning["per_class_thresholds"]
    existing["threshold_tuning"] = {
        k: v for k, v in tuning.items() if k != "per_class_thresholds"
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return tuning


def evaluate_bigearthnet_test(
    checkpoint_path: Path,
    dataset_dir: Path,
    max_samples: int | None = None,
    batch_size: int = 64,
    per_class_thresholds: dict[str, float] | None = None,
    metrics_path: Path = DEFAULT_FUSION_METRICS_PATH,
) -> dict[str, Any]:
    """Evaluate the trained OpticalSARFusion checkpoint on the held-out BigEarthNet test split."""
    probs, targets, class_names, ckpt = collect_fusion_predictions(
        checkpoint_path,
        dataset_dir,
        split="test",
        max_samples=max_samples,
        batch_size=batch_size,
    )
    threshold = float(ckpt["threshold"])
    baseline_metrics = compute_multilabel_threshold_metrics(probs, targets, threshold)
    baseline_metrics["loss"] = ckpt["eval_loss"]

    if per_class_thresholds is not None:
        thr_map = {str(n): float(per_class_thresholds.get(n, threshold)) for n in class_names}
        loaded_tuned = True
    else:
        thr_map, loaded_tuned = load_per_class_thresholds(
            class_names,
            default_threshold=threshold,
            metrics_path=metrics_path,
        )

    if loaded_tuned:
        thr_vec = np.array([thr_map[n] for n in class_names], dtype=np.float32)
        metrics = compute_multilabel_threshold_metrics(probs, targets, thr_vec)
        metrics["loss"] = ckpt["eval_loss"]
    else:
        metrics = baseline_metrics

    return {
        "status": "evaluated",
        "dataset": "BigEarthNet v2.0 (reBEN Lithuania Summer LMDB)",
        "split": "test",
        "num_evaluated": int(probs.shape[0]),
        "threshold": threshold,
        "per_class_thresholds": thr_map if loaded_tuned else None,
        "metrics": metrics,
        "baseline_threshold_metrics": baseline_metrics,
        "checkpoint_val_metrics": ckpt.get("metrics", {}),
    }


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _resolve_rsvqa_model_source(model_path: str) -> str:
    candidate = Path(model_path)
    if candidate.exists():
        return str(candidate)
    repo_candidate = REPO_ROOT / model_path
    if repo_candidate.exists():
        return str(repo_candidate)
    return model_path


def evaluate_rsvqa_lr(
    dataset_dir: Path,
    limit: int = 100,
    model_path: str = "Salesforce/blip-vqa-base",
    heldout_only: bool = False,
) -> dict[str, Any]:
    """Evaluate BLIP-VQA on local RSVQA-LR validation samples."""
    from io import BytesIO
    from datasets import DatasetDict, load_from_disk

    resolved_path = _resolve_rsvqa_model_source(model_path)
    use_default_tool = model_path == "Salesforce/blip-vqa-base"
    if use_default_tool:
        from agent.tools.single_image import answer_question
        processor = None
        model = None
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        from transformers import AutoProcessor, BlipForQuestionAnswering

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = AutoProcessor.from_pretrained(resolved_path, trust_remote_code=False)
        model = BlipForQuestionAnswering.from_pretrained(resolved_path, trust_remote_code=False).to(device).eval()

    ds = load_from_disk(str(dataset_dir))
    val_split_file: Path | None = None
    if heldout_only:
        val_split_file = Path(resolved_path) / "val_split.json"
        if not val_split_file.is_file():
            raise FileNotFoundError(
                f"--rsvqa-heldout-only requires {val_split_file}, but it was not found. "
                "Train with scripts/train_rsvqa.py or point --rsvqa-model-path to a checkpoint directory containing val_split.json."
            )
        split_info = json.loads(val_split_file.read_text(encoding="utf-8"))
        val_indices = [int(idx) for idx in split_info.get("val_indices", [])]
        if not val_indices:
            raise ValueError(f"{val_split_file} does not contain any val_indices.")
        dataset_split = split_info.get("dataset_split")
        if isinstance(ds, DatasetDict):
            if not dataset_split or dataset_split not in ds:
                raise ValueError(
                    f"{val_split_file} must identify a valid dataset_split for this DatasetDict."
                )
            ds = ds[dataset_split]
        elif dataset_split is not None:
            raise ValueError(
                f"{val_split_file} identifies dataset_split={dataset_split!r}, but the loaded dataset is not a DatasetDict."
            )
        invalid_indices = [idx for idx in val_indices if idx < 0 or idx >= len(ds)]
        if invalid_indices:
            raise ValueError(
                f"{val_split_file} contains indices outside the selected dataset split (size={len(ds)})."
            )
        ds = ds.select(val_indices)

    n = len(ds) if limit <= 0 else min(limit, len(ds))
    exact = 0
    relaxed = 0
    confidences: list[float] = []
    by_type: dict[str, list[int]] = {"yes_no": [], "rural_urban": [], "numeric": [], "other": []}

    for i in range(n):
        row = ds[i]
        rgb_image = row["image"].convert("RGB")
        if use_default_tool:
            buf = BytesIO()
            rgb_image.save(buf, format="PNG")
            res = answer_question(buf.getvalue(), f"rsvqa_{i}.png", row["question"])
        else:
            encoded = processor(rgb_image, str(row["question"]), return_tensors="pt").to(device)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=40,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            ans_text = processor.decode(generated.sequences[0], skip_special_tokens=True).strip()
            conf = 0.0
            if generated.scores:
                token_ids = generated.sequences[0, -len(generated.scores):]
                token_probs = [
                    score[0].float().softmax(dim=-1)[int(token_id)].item()
                    for score, token_id in zip(generated.scores, token_ids)
                ]
                if token_probs:
                    conf = float(np.clip(np.mean(token_probs), 0.0, 1.0))
            res = {"answer": ans_text, "confidence": conf}

        pred = _normalize_text(res["answer"])
        gold = _normalize_text(row["answer"])
        is_exact = int(pred == gold)
        exact += is_exact
        if gold and (gold in pred or pred in gold):
            relaxed += 1
        if res.get("confidence") is not None:
            confidences.append(float(res["confidence"]))

        if gold in {"yes", "no"}:
            by_type["yes_no"].append(is_exact)
        elif gold in {"rural", "urban"}:
            by_type["rural_urban"].append(is_exact)
        elif gold.isdigit():
            by_type["numeric"].append(is_exact)
        else:
            by_type["other"].append(is_exact)

        if (i + 1) % 20 == 0 or (i + 1) == n:
            print(f"[RSVQA-LR] {i + 1}/{n} | exact_acc={exact / (i + 1):.3f}", flush=True)

    category_accuracy = {
        k: {"count": len(v), "exact_match_accuracy": float(np.mean(v))}
        for k, v in by_type.items()
        if v
    }
    return {
        "status": "evaluated",
        "dataset": "dmarsili/RSVQA-LR-2k",
        "split": "validation_heldout" if heldout_only else "validation",
        "heldout_only": heldout_only,
        "val_split_path": _report_path(val_split_file) if val_split_file is not None else None,
        "model": model_path,
        "num_evaluated": n,
        "exact_match_accuracy": exact / max(n, 1),
        "relaxed_match_accuracy": relaxed / max(n, 1),
        "mean_confidence": float(np.mean(confidences)) if confidences else None,
        "category_breakdown": category_accuracy,
    }


def evaluate_vrsbench(
    vrsbench_dir: Path,
    limit: int = 0,
    model_path: str = "Salesforce/blip-vqa-base",
) -> dict[str, Any]:
    """Evaluate BLIP-VQA on local VRSBench images and QA pairs."""
    from transformers import AutoProcessor, BlipForQuestionAnswering

    ann_path = vrsbench_dir / "vrsbench_250.json"
    records = json.loads(ann_path.read_text(encoding="utf-8"))
    missing_images = [
        str(row["image"])
        for row in records
        if not (vrsbench_dir / str(row["image"])).is_file()
    ]
    if missing_images:
        return {
            "status": "blocked_missing_images",
            "dataset": "xiang709/VRSBench",
            "annotation_rows": len(records),
            "missing_images_count": len(missing_images),
            "reason": (
                f"vrsbench_250.json is present locally, but {len(missing_images)}/{len(records)} "
                "VRSBench PNG image files are missing. Run: python scripts/download_subsets.py --vrsbench-images"
            ),
        }

    resolved_path = _resolve_rsvqa_model_source(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(resolved_path, trust_remote_code=False)
    model = BlipForQuestionAnswering.from_pretrained(resolved_path, trust_remote_code=False).to(device).eval()

    qa_items: list[tuple[Path, str, str, str]] = []
    for row in records:
        img_path = vrsbench_dir / str(row["image"])
        for qa in row.get("qa_pairs", []):
            qa_items.append(
                (
                    img_path,
                    str(qa["question"]),
                    str(qa["answer"]),
                    str(qa.get("type", "other")),
                )
            )

    total_qa = len(qa_items)
    n = total_qa if limit <= 0 else min(limit, total_qa)
    exact = 0
    relaxed = 0
    confidences: list[float] = []
    by_type: dict[str, list[int]] = {}
    eval_images: set[Path] = set()

    for idx in range(n):
        img_path, question, gold_raw, qa_type = qa_items[idx]
        eval_images.add(img_path)
        with Image.open(img_path) as im:
            rgb_image = im.convert("RGB")

        encoded = processor(rgb_image, question, return_tensors="pt").to(device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=40,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )
        ans_text = processor.decode(generated.sequences[0], skip_special_tokens=True).strip()
        conf = 0.0
        if generated.scores:
            token_ids = generated.sequences[0, -len(generated.scores):]
            token_probs = [
                score[0].float().softmax(dim=-1)[int(token_id)].item()
                for score, token_id in zip(generated.scores, token_ids)
            ]
            if token_probs:
                conf = float(np.clip(np.mean(token_probs), 0.0, 1.0))
        confidences.append(conf)

        pred = _normalize_text(ans_text)
        gold = _normalize_text(gold_raw)
        is_exact = int(pred == gold)
        exact += is_exact
        if gold and (gold in pred or pred in gold):
            relaxed += 1
        by_type.setdefault(qa_type, []).append(is_exact)

        if (idx + 1) % 100 == 0 or (idx + 1) == n:
            print(f"[VRSBench] {idx + 1}/{n} | exact_acc={exact / (idx + 1):.3f}", flush=True)

    category_accuracy = {
        k: {"count": len(v), "exact_match_accuracy": float(np.mean(v))}
        for k, v in sorted(by_type.items())
    }
    return {
        "status": "evaluated",
        "dataset": "xiang709/VRSBench",
        "split": "validation",
        "model": model_path,
        "images_verified": len(records),
        "num_images_evaluated": len(eval_images),
        "num_evaluated": n,
        "exact_match_accuracy": exact / max(n, 1),
        "relaxed_match_accuracy": relaxed / max(n, 1),
        "mean_confidence": float(np.mean(confidences)) if confidences else None,
        "category_breakdown": category_accuracy,
    }


def _resolve_cdvqa_image_path(cdvqa_root: Path, rel_path: str) -> Path:
    normalized = rel_path.replace("\\", "/").lstrip("./")
    prefix = "TEOChatlas/eval/"
    if normalized.startswith(prefix):
        return cdvqa_root / "eval" / "TEOChatlas_images" / normalized[len(prefix) :]
    return cdvqa_root / "eval" / "TEOChatlas_images" / normalized


def _parse_cdvqa_options(prompt: str) -> list[str]:
    match = re.search(r"Choose from one of the following options:\s*([^\n]+)", prompt, flags=re.IGNORECASE)
    if not match:
        return []
    raw_opts = match.group(1).strip().rstrip(".")
    return [opt.strip() for opt in raw_opts.split(",") if opt.strip()]


def _bucket_midpoint(option: str) -> float:
    opt = option.strip()
    if opt == "0":
        return 0.0
    m = re.match(r"(\d+)_to_(\d+)", opt)
    if m:
        return 0.5 * (float(m.group(1)) + float(m.group(2)))
    if opt.isdigit():
        return float(opt)
    return 0.0


def evaluate_cdvqa(
    cdvqa_root: Path,
    limit: int = 200,
    grid_size: int = 8,
) -> dict[str, Any]:
    """Evaluate bi-temporal CLIP feature-difference change analysis on local CDVQA pairs."""
    import torch.nn.functional as F

    ann_path = cdvqa_root / "eval" / "CDVQA.json"
    records = json.loads(ann_path.read_text(encoding="utf-8"))
    ext_cdvqa_dir = cdvqa_root / "eval" / "TEOChatlas_images" / "External_images" / "CDVQA"
    unique_paths = {
        _resolve_cdvqa_image_path(cdvqa_root, str(rel))
        for row in records
        for rel in row.get("video", [])
    }
    present_count = sum(1 for p in unique_paths if p.is_file())
    if not ext_cdvqa_dir.exists() or present_count < len(unique_paths):
        return {
            "status": "blocked_missing_images",
            "dataset": "CDVQA (via TEOChatlas)",
            "annotation_rows": len(records),
            "unique_images_expected": len(unique_paths),
            "unique_images_present": present_count,
            "reason": (
                "CDVQA.json references TEOChatlas/eval/External_images/CDVQA/*_1.png and *_2.png; "
                f"found {present_count}/{len(unique_paths)} locally. "
                "Run: python scripts/download_subsets.py --cdvqa-images"
            ),
        }

    n = len(records) if limit <= 0 else min(limit, len(records))
    processor, clip_model, device = load_clip_model()

    def _encode_texts(texts: list[str]) -> np.ndarray:
        txt_inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            raw_txt = clip_model.get_text_features(**txt_inputs)
            if not isinstance(raw_txt, torch.Tensor):
                raw_txt = getattr(raw_txt, "text_embeds", getattr(raw_txt, "pooler_output", raw_txt))
            return F.normalize(raw_txt.float(), dim=-1).cpu().numpy()

    def _encode_patches(img: Image.Image) -> np.ndarray:
        w, h = img.size
        cw, ch = w / grid_size, h / grid_size
        crops = [
            img.crop((round(col * cw), round(row * ch), round((col + 1) * cw), round((row + 1) * ch)))
            for row in range(grid_size)
            for col in range(grid_size)
        ]
        img_inputs = processor(images=crops, return_tensors="pt").to(device)
        with torch.inference_mode():
            raw_img = clip_model.get_image_features(**img_inputs)
            if not isinstance(raw_img, torch.Tensor):
                raw_img = getattr(raw_img, "image_embeds", getattr(raw_img, "pooler_output", raw_img))
            return F.normalize(raw_img.float(), dim=-1).cpu().numpy()

    pair_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    text_cache: dict[str, np.ndarray] = {}

    def _get_text_emb(label: str) -> np.ndarray:
        cleaned = label.replace("_", " ").strip()
        if cleaned not in text_cache:
            text_cache[cleaned] = _encode_texts([f"satellite imagery showing {cleaned}"])[0]
        return text_cache[cleaned]

    exact = 0
    by_type: dict[str, list[int]] = {"yes_no": [], "percentage": [], "land_cover_type": [], "other": []}

    for idx in range(n):
        row = records[idx]
        pair_rels = row["video"]
        path_a = _resolve_cdvqa_image_path(cdvqa_root, str(pair_rels[0]))
        path_b = _resolve_cdvqa_image_path(cdvqa_root, str(pair_rels[1]))
        cache_key = (str(path_a), str(path_b))
        if cache_key not in pair_cache:
            with Image.open(path_a) as im_a, Image.open(path_b) as im_b:
                emb_a = _encode_patches(im_a.convert("RGB"))
                emb_b = _encode_patches(im_b.convert("RGB"))
            diff = np.linalg.norm(emb_a - emb_b, axis=-1)
            thresh = float(diff.mean() + 0.5 * diff.std())
            changed_mask = diff > thresh
            pair_cache[cache_key] = (emb_a, emb_b, diff, changed_mask)

        emb_a, emb_b, diff, changed_mask = pair_cache[cache_key]
        prompt = str(row["conversations"][0]["value"])
        gold_raw = str(row["conversations"][1]["value"]).strip()
        gold = _normalize_text(gold_raw)
        options = _parse_cdvqa_options(prompt)
        prompt_lower = prompt.lower()

        if "answer with yes or no" in prompt_lower:
            q_cat = "yes_no"
            # Check if a specific class is queried (e.g. "areas of trees", "regions of buildings")
            m_cls = re.search(r"(?:areas|regions)\s+of\s+([a-z0-9_\-\s]+?)\s+change", prompt_lower)
            if m_cls:
                cls_emb = _get_text_emb(m_cls.group(1))
                cls_sim = np.maximum(emb_a @ cls_emb, emb_b @ cls_emb)
                top_mask = cls_sim >= np.percentile(cls_sim, 75)
                has_change = bool((diff[top_mask] > float(diff.mean() + 0.5 * diff.std())).any())
            else:
                has_change = bool(changed_mask.any())
            pred_raw = "yes" if has_change else "no"
        elif options and any(opt == "0" or "_to_" in opt for opt in options):
            q_cat = "percentage"
            pct_changed = 100.0 * float(changed_mask.mean())
            target_pct = (100.0 - pct_changed) if ("unchanged" in prompt_lower or "non-change" in prompt_lower) else pct_changed
            pred_raw = min(options, key=lambda opt: abs(_bucket_midpoint(opt) - target_pct))
        elif options:
            q_cat = "land_cover_type"
            weights = diff / max(float(diff.sum()), 1e-6)
            scores: list[tuple[float, str]] = []
            for opt in options:
                opt_emb = _get_text_emb(opt)
                sim = np.maximum(emb_a @ opt_emb, emb_b @ opt_emb)
                scores.append((float((sim * weights).sum()), opt))
            pick_min = "smallest" in prompt_lower or "least" in prompt_lower
            pred_raw = (min if pick_min else max)(scores, key=lambda pair: pair[0])[1]
        else:
            q_cat = "other"
            pred_raw = "yes" if changed_mask.any() else "no"

        is_exact = int(_normalize_text(pred_raw) == gold)
        exact += is_exact
        by_type[q_cat].append(is_exact)

        if (idx + 1) % 50 == 0 or (idx + 1) == n:
            print(f"[CDVQA] {idx + 1}/{n} | exact_acc={exact / (idx + 1):.3f}", flush=True)

    category_accuracy = {
        k: {"count": len(v), "exact_match_accuracy": float(np.mean(v))}
        for k, v in by_type.items()
        if v
    }
    return {
        "status": "evaluated",
        "dataset": "CDVQA (via TEOChatlas)",
        "split": "eval",
        "method": "openai/clip-vit-base-patch32 · patch feature difference & zero-shot class similarity",
        "unique_images_verified": present_count,
        "unique_pairs_evaluated": len(pair_cache),
        "num_evaluated": n,
        "exact_match_accuracy": exact / max(n, 1),
        "category_breakdown": category_accuracy,
    }


def inspect_dataset_manifests(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Inspect all 4 datasets on disk and build accurate split manifests."""
    import pandas as pd
    from datasets import load_from_disk

    manifests: dict[str, Any] = {}

    ben_meta = repo_root / "datasets" / "bigearthnet_subset" / "metadata_lithuania_summer.parquet"
    df = pd.read_parquet(ben_meta)
    manifests["bigearthnet"] = {
        "local_path": "datasets/bigearthnet_subset/",
        "format": "LMDB + Parquet (reBEN Lithuania Summer Subset)",
        "total_rows": int(len(df)),
        "splits": {str(k): int(v) for k, v in df["split"].value_counts().items()},
        "num_classes": int(len({str(lbl) for row in df["labels"] for lbl in row})),
    }

    rsvqa_dir = repo_root / "datasets" / "rsvqa_lr"
    rsvqa_ds = load_from_disk(str(rsvqa_dir))
    manifests["rsvqa_lr"] = {
        "local_path": "datasets/rsvqa_lr/",
        "source": "dmarsili/RSVQA-LR-2k",
        "splits": {"validation": int(len(rsvqa_ds))},
        "images_present": True,
    }

    cdvqa_json = repo_root / "datasets" / "cdvqa" / "eval" / "CDVQA.json"
    cd_data = json.loads(cdvqa_json.read_text(encoding="utf-8"))
    ext_cdvqa_dir = repo_root / "datasets" / "cdvqa" / "eval" / "TEOChatlas_images" / "External_images" / "CDVQA"
    teo_dir = repo_root / "datasets" / "cdvqa" / "eval" / "TEOChatlas_images"
    cdvqa_images = list(ext_cdvqa_dir.glob("*.png")) if ext_cdvqa_dir.exists() else []
    manifests["cdvqa"] = {
        "local_path": "datasets/cdvqa/",
        "annotations_file": "datasets/cdvqa/eval/CDVQA.json",
        "annotation_rows": int(len(cd_data)),
        "external_cdvqa_images_present": len(cdvqa_images) > 0,
        "local_image_count": len(cdvqa_images),
        "available_teochatlas_subsets": sorted(p.name for p in teo_dir.iterdir() if p.is_dir()) if teo_dir.exists() else [],
    }

    vrs_json = repo_root / "datasets" / "vrsbench" / "vrsbench_250.json"
    vrs_data = json.loads(vrs_json.read_text(encoding="utf-8"))
    vrs_images = list((repo_root / "datasets" / "vrsbench").glob("*.png"))
    manifests["vrsbench"] = {
        "local_path": "datasets/vrsbench/",
        "annotations_file": "datasets/vrsbench/vrsbench_250.json",
        "annotation_rows": int(len(vrs_data)),
        "images_present": len(vrs_images) > 0,
        "local_image_count": len(vrs_images),
    }
    return manifests


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export demo pairs and evaluate Vigyaan benchmarks.")
    parser.add_argument("--bigearthnet-max-test", type=int, default=500, help="Max BigEarthNet test tiles (0 = all 2151).")
    parser.add_argument("--eval-rsvqa", action="store_true", help="Also run BLIP-VQA evaluation on RSVQA-LR.")
    parser.add_argument("--rsvqa-limit", type=int, default=100)
    parser.add_argument(
        "--rsvqa-model-path",
        type=str,
        default="Salesforce/blip-vqa-base",
        help="HF model ID or local checkpoint directory for RSVQA-LR evaluation.",
    )
    parser.add_argument(
        "--rsvqa-heldout-only",
        action="store_true",
        help="Filter RSVQA-LR evaluation strictly to val_split.json inside --rsvqa-model-path.",
    )
    parser.add_argument("--cdvqa-limit", type=int, default=200, help="Max CDVQA samples to evaluate (0 = all).")
    parser.add_argument("--vrsbench-limit", type=int, default=0, help="Max VRSBench QA pairs to evaluate (0 = all).")
    parser.add_argument(
        "--vrsbench-model-path",
        type=str,
        default="Salesforce/blip-vqa-base",
        help="HF model ID or local checkpoint directory for VRSBench evaluation.",
    )
    parser.add_argument("--skip-export-samples", action="store_true")
    parser.add_argument(
        "--tune-thresholds",
        action="store_true",
        help="Tune validation-split per-class thresholds and save to evaluation/optical_sar_training_metrics.json.",
    )
    parser.add_argument(
        "--bigearthnet-max-val",
        type=int,
        default=0,
        help="Max BigEarthNet validation tiles for threshold tuning (0 = all).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    eval_dir = REPO_ROOT / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = REPO_ROOT / "models" / "optical_sar_fusion.pt"
    metrics_path = eval_dir / "optical_sar_training_metrics.json"
    tuned_thresholds: dict[str, float] | None = None
    if args.tune_thresholds:
        max_val = None if args.bigearthnet_max_val <= 0 else args.bigearthnet_max_val
        tuning = tune_bigearthnet_thresholds(
            ckpt_path,
            REPO_ROOT / "datasets" / "bigearthnet_subset",
            metrics_path=metrics_path,
            max_samples=max_val,
        )
        tuned_thresholds = tuning["per_class_thresholds"]
        print(json.dumps(tuning, indent=2))

    samples_manifest = None if args.skip_export_samples else export_demo_samples(REPO_ROOT)
    manifests = inspect_dataset_manifests(REPO_ROOT)
    (eval_dir / "dataset_split_manifests.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")

    ckpt_info = {
        "path": "models/optical_sar_fusion.pt",
        "exists": ckpt_path.is_file(),
        "size_bytes": ckpt_path.stat().st_size if ckpt_path.is_file() else 0,
        "sha256": sha256_file(ckpt_path) if ckpt_path.is_file() else None,
    }

    max_test = None if args.bigearthnet_max_test <= 0 else args.bigearthnet_max_test
    ben_result = evaluate_bigearthnet_test(
        ckpt_path,
        REPO_ROOT / "datasets" / "bigearthnet_subset",
        max_samples=max_test,
        per_class_thresholds=tuned_thresholds,
        metrics_path=metrics_path,
    )

    if args.eval_rsvqa:
        rsvqa_result = evaluate_rsvqa_lr(
            REPO_ROOT / "datasets" / "rsvqa_lr",
            limit=args.rsvqa_limit,
            model_path=args.rsvqa_model_path,
            heldout_only=args.rsvqa_heldout_only,
        )
    else:
        rsvqa_result = {
            "status": "not_run_offline_weights_uncached",
            "dataset": "dmarsili/RSVQA-LR-2k",
            "split": "validation (2000 available locally)",
            "reason": "Salesforce/blip-vqa-base weights are not cached locally; run with --eval-rsvqa when online.",
        }

    cdvqa_result = evaluate_cdvqa(
        REPO_ROOT / "datasets" / "cdvqa",
        limit=args.cdvqa_limit,
    )

    vrsbench_result = evaluate_vrsbench(
        REPO_ROOT / "datasets" / "vrsbench",
        limit=args.vrsbench_limit,
        model_path=args.vrsbench_model_path,
    )

    # Verify demo inference on samples/optical_sar_pair/ with real checkpoint
    demo_fusion_checks: list[dict[str, Any]] = []
    if samples_manifest is not None:
        for item in samples_manifest["optical_sar_pair"]:
            res = run_optical_sar_fusion(
                REPO_ROOT / item["optical"],
                REPO_ROOT / item["sar"],
                modalities=["Optical", "SAR"],
                checkpoint_path=ckpt_path,
            )
            demo_fusion_checks.append(
                {
                    "id": item["id"],
                    "ground_truth_labels": item["labels"],
                    "answer": res["answer"],
                    "confidence": res["confidence"],
                }
            )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": ckpt_info,
        "commands": {
            "train_kaggle_t4x2": (
                "python scripts/train_optical_sar.py --data-source lmdb "
                "--max-train-samples 2500 --max-val-samples 500 --epochs 8 --batch-size 32"
            ),
            "evaluate_bigearthnet_test": f"python scripts/evaluate_benchmarks.py --bigearthnet-max-test {args.bigearthnet_max_test}",
            "evaluate_with_rsvqa": (
                f"python scripts/evaluate_benchmarks.py --bigearthnet-max-test {args.bigearthnet_max_test} "
                f"--eval-rsvqa --rsvqa-limit {args.rsvqa_limit} --rsvqa-model-path {args.rsvqa_model_path}"
                + (" --rsvqa-heldout-only" if args.rsvqa_heldout_only else "")
                + f" --cdvqa-limit {args.cdvqa_limit} --vrsbench-limit {args.vrsbench_limit}"
            ),
        },
        "benchmarks": {
            "BigEarthNet": ben_result,
            "RSVQA-LR": rsvqa_result,
            "CDVQA": cdvqa_result,
            "VRSBench": vrsbench_result,
        },
        "demo_optical_sar_checks": demo_fusion_checks,
    }
    (eval_dir / "benchmark_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["benchmarks"], indent=2))


if __name__ == "__main__":
    main()
