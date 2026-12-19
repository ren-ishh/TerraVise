"""Train the dual-encoder OpticalSARFusion model on a ~2,500-tile BigEarthNet subset.

Supports both:
  1. Local pre-converted LMDB + Parquet (datasets/bigearthnet_subset/)
  2. Hugging Face streaming (e.g., GFM-Bench/BigEarthNet or Ehzoahis/BigEarthNet on Kaggle GPU T4 x2)

Saves:
  - Model checkpoint (never Git-committed): models/optical_sar_fusion.pt
  - Training loss curve + before/after validation metrics plot: evaluation/optical_sar_training_curve.png
  - Structured training & validation metrics JSON: evaluation/optical_sar_training_metrics.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import lmdb

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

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

from agent.tools.paired_image import BIGEARTHNET_19_CLASSES, DEFAULT_CLIP_MODEL_ID, OpticalSARFusion
from preprocessing.image_io import CLIP_IMAGE_SIZE, _scale_band, normalize_sar_band, to_clip_array


@dataclass(frozen=True)
class TrainingSample:
    optical_tensor: torch.Tensor
    sar_tensor: torch.Tensor
    target: torch.Tensor


class TensorPairDataset(Dataset):
    """In-memory paired (optical, SAR, multi-hot label) dataset."""

    def __init__(self, optical: torch.Tensor, sar: torch.Tensor, targets: torch.Tensor) -> None:
        self.optical = optical
        self.sar = sar
        self.targets = targets

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.optical[idx], self.sar[idx], self.targets[idx]


_LMDB_ENV_CACHE: dict[tuple[int, str], lmdb.Environment] = {}


class LMDBBigEarthNetDataset(Dataset):
    """Lazy LMDB reader for reBEN (BigEarthNet v2.0) paired Sentinel-1 / Sentinel-2 patches."""

    def __init__(
        self,
        lmdb_path: Path,
        rows: list[tuple[str, str, np.ndarray]],
        size: tuple[int, int] = CLIP_IMAGE_SIZE,
    ) -> None:
        self.lmdb_path = str(lmdb_path)
        self.rows = rows
        self.size = size
        self._env: lmdb.Environment | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_env"] = None
        return state

    def _get_env(self) -> lmdb.Environment:
        if self._env is None:
            import lmdb

            key = (os.getpid(), os.path.abspath(str(self.lmdb_path)))
            env = _LMDB_ENV_CACHE.get(key)
            if env is None:
                env = lmdb.open(
                    key[1],
                    readonly=True,
                    lock=False,
                    readahead=False,
                    meminit=False,
                )
                _LMDB_ENV_CACHE[key] = env
            self._env = env
        return self._env

    # Shared LMDB environments live in _LMDB_ENV_CACHE for the process lifetime;
    # do not close self._env in __del__ while sibling datasets still use it.

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from safetensors.numpy import load as safetensor_load

        patch_id, s1_name, target = self.rows[idx]
        env = self._get_env()
        with env.begin(write=False) as txn:
            s2_raw = txn.get(patch_id.encode("utf-8"))
            s1_raw = txn.get(s1_name.encode("utf-8"))
        if s2_raw is None or s1_raw is None:
            raise KeyError(f"Missing LMDB entry for patch_id={patch_id!r} or s1_name={s1_name!r}")

        s2 = safetensor_load(s2_raw)
        s1 = safetensor_load(s1_raw)

        # Sentinel-2 true-color RGB: B04 (Red), B03 (Green), B02 (Blue)
        rgb = np.stack([_scale_band(s2["B04"]), _scale_band(s2["B03"]), _scale_band(s2["B02"])], axis=-1)
        opt_img = Image.fromarray(rgb, mode="RGB")

        # Single-channel SAR (VV) normalized and replicated to 3 channels for CLIP
        vv_band = s1["VV"] if "VV" in s1 else next(iter(s1.values()))
        sar_u8 = normalize_sar_band(vv_band)
        sar_img = Image.fromarray(np.stack([sar_u8, sar_u8, sar_u8], axis=-1), mode="RGB")

        opt_tensor = torch.from_numpy(to_clip_array(opt_img, size=self.size))
        sar_tensor = torch.from_numpy(to_clip_array(sar_img, size=self.size))
        return opt_tensor, sar_tensor, torch.from_numpy(target.astype(np.float32))


def _array_to_rgb_pil(arr_or_img: Any, *, is_sar: bool) -> Image.Image:
    """Convert PIL Image or numpy array (2D/3D/multi-band) into a 3-channel RGB PIL Image."""
    if isinstance(arr_or_img, Image.Image):
        rgb = arr_or_img.convert("RGB")
        if is_sar:
            gray = np.asarray(rgb).mean(axis=-1)
            ch = normalize_sar_band(gray, source_dtype=np.uint8)
            return Image.fromarray(np.stack([ch, ch, ch], axis=-1), mode="RGB")
        return rgb

    arr = np.asarray(arr_or_img)
    if arr.ndim == 2:
        ch = normalize_sar_band(arr) if is_sar else _scale_band(arr)
        return Image.fromarray(np.stack([ch, ch, ch], axis=-1), mode="RGB")

    # Normalize channel axis to (C, H, W)
    if arr.ndim == 3 and arr.shape[-1] <= 16 and arr.shape[0] > 16:
        arr = np.transpose(arr, (2, 0, 1))

    if is_sar:
        ch = normalize_sar_band(arr[0])
        return Image.fromarray(np.stack([ch, ch, ch], axis=-1), mode="RGB")

    # Sentinel-2 12/13-band ordering typically puts B02, B03, B04 at indices 1, 2, 3
    if arr.shape[0] >= 10:
        r, g, b = _scale_band(arr[3]), _scale_band(arr[2]), _scale_band(arr[1])
    elif arr.shape[0] >= 3:
        r, g, b = _scale_band(arr[0]), _scale_band(arr[1]), _scale_band(arr[2])
    else:
        ch = _scale_band(arr[0])
        r = g = b = ch
    return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")


def _build_lmdb_datasets(
    dataset_dir: Path,
    max_train: int,
    max_val: int,
    seed: int,
) -> tuple[Dataset, Dataset, list[str]]:
    import pandas as pd

    metadata_path = dataset_dir / "metadata_lithuania_summer.parquet"
    lmdb_path = dataset_dir / "BENv2_lithuania_summer.lmdb"
    if not metadata_path.is_file() or not lmdb_path.exists():
        raise FileNotFoundError(
            f"Expected {metadata_path} and {lmdb_path} for local BigEarthNet LMDB training."
        )

    df = pd.read_parquet(metadata_path)
    class_names = sorted({str(lbl) for row in df["labels"] for lbl in row})
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    def _make_rows(split_name: str, limit: int) -> list[tuple[str, str, np.ndarray]]:
        sub = df[df["split"] == split_name]
        if len(sub) > limit:
            sub = sub.sample(n=limit, random_state=seed)
        rows: list[tuple[str, str, np.ndarray]] = []
        for _, rec in sub.iterrows():
            vec = np.zeros(len(class_names), dtype=np.float32)
            for lbl in rec["labels"]:
                vec[class_to_idx[str(lbl)]] = 1.0
            rows.append((str(rec["patch_id"]), str(rec["s1_name"]), vec))
        return rows

    train_rows = _make_rows("train", max_train)
    val_rows = _make_rows("validation", max_val)
    return LMDBBigEarthNetDataset(lmdb_path, train_rows), LMDBBigEarthNetDataset(lmdb_path, val_rows), class_names


def _extract_hf_sample(sample: dict[str, Any]) -> tuple[Image.Image, Image.Image, list[str | int]]:
    opt_raw = (
        sample.get("s2")
        or sample.get("optical")
        or sample.get("sentinel2")
        or sample.get("image")
    )
    if opt_raw is None and {"B04", "B03", "B02"}.issubset(sample.keys()):
        opt_raw = np.stack([sample["B04"], sample["B03"], sample["B02"]], axis=0)

    sar_raw = sample.get("s1") or sample.get("sar") or sample.get("sentinel1")
    if sar_raw is None and "VV" in sample:
        sar_raw = sample["VV"]

    if opt_raw is None or sar_raw is None:
        raise KeyError(
            f"Could not locate optical and SAR fields in Hugging Face sample keys: {list(sample.keys())}"
        )

    labels_raw = sample.get("labels", sample.get("label", []))
    if isinstance(labels_raw, (int, str)):
        labels_list: list[str | int] = [labels_raw]
    else:
        labels_list = list(labels_raw)
    return _array_to_rgb_pil(opt_raw, is_sar=False), _array_to_rgb_pil(sar_raw, is_sar=True), labels_list


def _build_hf_datasets(
    hf_dataset_id: str,
    max_train: int,
    max_val: int,
    seed: int,
    allow_remote_code: bool = False,
) -> tuple[Dataset, Dataset, list[str]]:
    from datasets import load_dataset

    total = max_train + max_val
    # Remote dataset code is opt-in only (--allow-remote-code); the default
    # path must never execute code shipped by a dataset repository.
    stream = load_dataset(
        hf_dataset_id,
        split="train",
        streaming=True,
        trust_remote_code=allow_remote_code,
    )
    raw_samples = list(stream.take(total))
    if len(raw_samples) < 2:
        raise RuntimeError(f"Expected >= 2 streamed samples from {hf_dataset_id}, got {len(raw_samples)}.")

    extracted = [_extract_hf_sample(item) for item in raw_samples]
    first_labels = extracted[0][2]
    if first_labels and isinstance(first_labels[0], int) and len(first_labels) != len(BIGEARTHNET_19_CLASSES):
        class_names = list(BIGEARTHNET_19_CLASSES)
        use_int_idx = True
    elif first_labels and isinstance(first_labels[0], (int, float)) and len(first_labels) == len(BIGEARTHNET_19_CLASSES):
        class_names = list(BIGEARTHNET_19_CLASSES)
        use_int_idx = False
    else:
        class_names = sorted({str(lbl) for _, _, lbls in extracted for lbl in lbls})
        use_int_idx = False

    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    opt_tensors: list[torch.Tensor] = []
    sar_tensors: list[torch.Tensor] = []
    target_tensors: list[torch.Tensor] = []

    for opt_img, sar_img, lbls in extracted:
        opt_tensors.append(torch.from_numpy(to_clip_array(opt_img)))
        sar_tensors.append(torch.from_numpy(to_clip_array(sar_img)))
        if use_int_idx:
            vec = np.zeros(len(class_names), dtype=np.float32)
            for idx in lbls:
                if 0 <= int(idx) < len(class_names):
                    vec[int(idx)] = 1.0
        elif len(lbls) == len(class_names) and all(isinstance(x, (int, float)) for x in lbls):
            vec = np.asarray(lbls, dtype=np.float32)
        else:
            vec = np.zeros(len(class_names), dtype=np.float32)
            for lbl in lbls:
                vec[class_to_idx[str(lbl)]] = 1.0
        target_tensors.append(torch.from_numpy(vec))

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(extracted))
    split_at = min(max_train, len(extracted) - 1)
    train_idx, val_idx = perm[:split_at], perm[split_at:]

    opt_all = torch.stack(opt_tensors)
    sar_all = torch.stack(sar_tensors)
    tgt_all = torch.stack(target_tensors)

    return (
        TensorPairDataset(opt_all[train_idx], sar_all[train_idx], tgt_all[train_idx]),
        TensorPairDataset(opt_all[val_idx], sar_all[val_idx], tgt_all[val_idx]),
        class_names,
    )


def _build_synthetic_smoke_datasets(
    num_train: int = 48,
    num_val: int = 16,
    seed: int = 42,
) -> tuple[Dataset, Dataset, list[str]]:
    """Build deterministic separable optical+SAR synthetic pairs for offline pipeline verification."""
    rng = np.random.default_rng(seed)
    class_names = list(BIGEARTHNET_19_CLASSES[:6])
    num_classes = len(class_names)

    def _make_split(n: int) -> Dataset:
        opt = torch.zeros((n, 3, 224, 224), dtype=torch.float32)
        sar = torch.zeros((n, 3, 224, 224), dtype=torch.float32)
        tgt = torch.zeros((n, num_classes), dtype=torch.float32)
        for i in range(n):
            active = rng.choice(num_classes, size=2, replace=False)
            tgt[i, active] = 1.0
            opt[i, active[0] % 3] = 1.2
            sar[i] = 0.4 * float(active[1] + 1) / num_classes
        return TensorPairDataset(opt, sar, tgt)

    return _make_split(num_train), _make_split(num_val), class_names


def _compute_pos_weight(
    train_ds: Dataset,
    num_classes: int,
    max_pos_weight: float = 20.0,
) -> torch.Tensor:
    """Compute clamped per-class pos_weight = neg_count / pos_count for BCEWithLogitsLoss."""
    if hasattr(train_ds, "targets"):
        targets = train_ds.targets.detach().float().cpu()
    elif hasattr(train_ds, "rows"):
        rows = getattr(train_ds, "rows")
        targets = torch.from_numpy(np.stack([row[2] for row in rows], axis=0)).float()
    else:
        raise TypeError(f"Unsupported dataset type for pos_weight computation: {type(train_ds).__name__}")

    if targets.ndim != 2 or targets.shape[1] != num_classes:
        raise ValueError(f"Expected target matrix of shape (N, {num_classes}), got {tuple(targets.shape)}.")

    total = float(targets.shape[0])
    pos_counts = targets.sum(dim=0)
    neg_counts = total - pos_counts
    # Guard zero-positive classes while capping extreme weights for training stability.
    raw_weights = neg_counts / pos_counts.clamp(min=1.0)
    raw_weights = torch.where(pos_counts > 0, raw_weights, torch.ones_like(raw_weights))
    return raw_weights.clamp(min=1.0, max=float(max_pos_weight))


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_name: str,
    epochs: int,
    warmup_epochs: int,
    min_lr: float,
) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau:
    """Create a warmup+cosine, cosine, or ReduceLROnPlateau learning-rate scheduler."""
    if scheduler_name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=min_lr,
        )

    effective_warmup = min(max(warmup_epochs, 0), max(epochs - 1, 0))
    cosine_steps = max(epochs - effective_warmup, 1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_steps,
        eta_min=min_lr,
    )
    if effective_warmup == 0:
        return cosine

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.2,
        end_factor=1.0,
        total_iters=effective_warmup,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[effective_warmup],
    )


def _configure_trainable_layers(model: OpticalSARFusion, unfreeze_layers: int) -> list[dict[str, Any]]:
    """Freeze vision backbones except the top `unfreeze_layers` blocks + projection; keep MLP trainable."""
    encoder_params: list[torch.nn.Parameter] = []
    head_params = list(model.classifier.parameters())

    for encoder in (model.optical_encoder, model.sar_encoder):
        for param in encoder.parameters():
            param.requires_grad = False

        if unfreeze_layers > 0:
            layers = getattr(getattr(encoder, "vision_model", None), "encoder", None)
            layer_list = getattr(layers, "layers", []) if layers is not None else []
            for block in layer_list[-unfreeze_layers:]:
                for param in block.parameters():
                    param.requires_grad = True
                    encoder_params.append(param)
            for attr in ("post_layernorm",):
                mod = getattr(getattr(encoder, "vision_model", None), attr, None)
                if mod is not None:
                    for param in mod.parameters():
                        param.requires_grad = True
                        encoder_params.append(param)
            proj = getattr(encoder, "visual_projection", None)
            if proj is not None:
                for param in proj.parameters():
                    param.requires_grad = True
                    encoder_params.append(param)

    groups: list[dict[str, Any]] = [{"params": head_params, "role": "head"}]
    if encoder_params:
        groups.append({"params": encoder_params, "role": "encoder"})
    return groups


def _compute_multilabel_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute honest multi-label validation accuracy, Micro-F1, Macro-F1, and mAP."""
    from sklearn.metrics import average_precision_score, f1_score

    preds = (probs >= threshold).astype(np.int32)
    y_true = (targets >= 0.5).astype(np.int32)

    label_accuracy = float((preds == y_true).mean())
    exact_match = float((preds == y_true).all(axis=1).mean())
    micro_f1 = float(f1_score(y_true, preds, average="micro", zero_division=0))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))

    aps: list[float] = []
    for col in range(y_true.shape[1]):
        if 0 < y_true[:, col].sum() < y_true.shape[0]:
            aps.append(float(average_precision_score(y_true[:, col], probs[:, col])))
    mean_ap = float(np.mean(aps)) if aps else 0.0

    return {
        "label_accuracy": label_accuracy,
        "exact_match_accuracy": exact_match,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "map": mean_ap,
    }


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    threshold: float = 0.5,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for opt_x, sar_x, targets in loader:
        opt_x = opt_x.to(device, non_blocking=True)
        sar_x = sar_x.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(opt_x, sar_x)
        loss = criterion(logits, targets)
        bs = int(targets.shape[0])
        total_loss += float(loss.item()) * bs
        total_items += bs
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    metrics = _compute_multilabel_metrics(probs_np, targets_np, threshold=threshold)
    metrics["loss"] = total_loss / max(total_items, 1)
    return metrics


def save_training_curve(
    history: list[dict[str, float]],
    before_metrics: dict[str, float],
    after_metrics: dict[str, float],
    output_path: Path,
) -> None:
    """Save a 2-panel training loss curve and before/after validation metrics chart."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(item["epoch"]) for item in history]
    train_losses = [float(item["train_loss"]) for item in history]
    val_losses = [float(item["val_loss"]) for item in history]

    fig = Figure(figsize=(11, 4.6), dpi=150)
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)

    ax1.plot(epochs, train_losses, marker="o", linewidth=2.0, label="Train BCE Loss", color="#2563eb")
    ax1.plot(epochs, val_losses, marker="s", linewidth=2.0, label="Val BCE Loss", color="#dc2626")
    ax1.set_title("Optical–SAR Fusion Training & Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCEWithLogits Loss")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    metric_keys = ["label_accuracy", "micro_f1", "map"]
    metric_labels = ["Label Acc", "Micro-F1", "mAP"]
    before_vals = [before_metrics[k] for k in metric_keys]
    after_vals = [after_metrics[k] for k in metric_keys]
    x = np.arange(len(metric_keys))
    width = 0.34

    bars_before = ax2.bar(x - width / 2, before_vals, width, label="Before Training (Epoch 0)", color="#94a3b8")
    bars_after = ax2.bar(x + width / 2, after_vals, width, label="After Training (Best)", color="#16a34a")
    ax2.set_title("Validation Accuracy & F1 (Before vs After)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(metric_labels)
    ax2.set_ylim(0.0, 1.08)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend()

    for bars in (bars_before, bars_after):
        for bar in bars:
            val = float(bar.get_height())
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.tight_layout()
    fig.savefig(output_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train dual-encoder CLIP Optical–SAR Fusion on BigEarthNet.")
    parser.add_argument("--data-source", choices=("auto", "lmdb", "hf"), default="auto")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "datasets" / "bigearthnet_subset")
    parser.add_argument("--hf-dataset", type=str, default="GFM-Bench/BigEarthNet")
    parser.add_argument("--clip-model", type=str, default=DEFAULT_CLIP_MODEL_ID)
    parser.add_argument("--max-train-samples", type=int, default=2500)
    parser.add_argument("--max-val-samples", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--unfreeze-layers", type=int, default=2)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--encoder-lr", type=float, default=2e-5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--scheduler", choices=("cosine", "plateau"), default="cosine")
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--use-pos-weight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-pos-weight", type=float, default=20.0)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--require-gpu", action="store_true", help="Fail fast instead of falling back to CPU.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-path", type=Path, default=REPO_ROOT / "models" / "optical_sar_fusion.pt")
    parser.add_argument("--curve-path", type=Path, default=REPO_ROOT / "evaluation" / "optical_sar_training_curve.png")
    parser.add_argument("--metrics-path", type=Path, default=REPO_ROOT / "evaluation" / "optical_sar_training_metrics.json")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run a tiny offline smoke test with dummy encoders.")
    parser.add_argument(
        "--allow-remote-code",
        action="store_true",
        help="Explicitly allow executing remote dataset code for the HF BigEarthNet loader. Only use for a reviewed, trusted dataset revision.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.synthetic_smoke:
        from types import SimpleNamespace

        class _SmokeEncoder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(projection_dim=16)
                self.conv = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(48, 16))

            def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
                return SimpleNamespace(image_embeds=self.conv(pixel_values))

        train_ds, val_ds, class_names = _build_synthetic_smoke_datasets(seed=args.seed)
        base_model = OpticalSARFusion(
            num_classes=len(class_names),
            clip_model_id=args.clip_model,
            hidden_dim=64,
            dropout=args.dropout,
            optical_encoder=_SmokeEncoder(),
            sar_encoder=_SmokeEncoder(),
        )
    else:
        use_lmdb = args.data_source == "lmdb" or (
            args.data_source == "auto" and (args.dataset_dir / "BENv2_lithuania_summer.lmdb").exists()
        )
        if use_lmdb:
            print(f"Loading local BigEarthNet LMDB subset from {args.dataset_dir}...")
            train_ds, val_ds, class_names = _build_lmdb_datasets(
                args.dataset_dir,
                max_train=args.max_train_samples,
                max_val=args.max_val_samples,
                seed=args.seed,
            )
        else:
            print(f"Streaming BigEarthNet subset from Hugging Face ({args.hf_dataset})...")
            train_ds, val_ds, class_names = _build_hf_datasets(
                args.hf_dataset,
                max_train=args.max_train_samples,
                max_val=args.max_val_samples,
                seed=args.seed,
                allow_remote_code=args.allow_remote_code,
            )

        base_model = OpticalSARFusion(
            num_classes=len(class_names),
            clip_model_id=args.clip_model,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_gpu and device != "cuda":
        raise RuntimeError("--require-gpu was specified, but CUDA GPU is not available.")
    print(f"Training on device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    param_groups = _configure_trainable_layers(base_model, args.unfreeze_layers)
    optimizer_groups = [
        {
            "params": grp["params"],
            "lr": args.head_lr if grp["role"] == "head" else args.encoder_lr,
        }
        for grp in param_groups
    ]
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=args.weight_decay)
    scheduler = _build_scheduler(
        optimizer,
        scheduler_name=args.scheduler,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        min_lr=args.min_lr,
    )

    model: nn.Module = base_model.to(device)
    if device == "cuda" and torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs.")
        model = nn.DataParallel(model)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )

    pos_weight: torch.Tensor | None = None
    if args.use_pos_weight:
        pos_weight = _compute_pos_weight(train_ds, len(class_names), max_pos_weight=args.max_pos_weight)
        print(
            "Using class-imbalance pos_weight in BCEWithLogitsLoss "
            f"(min={float(pos_weight.min()):.2f}, max={float(pos_weight.max()):.2f})."
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    else:
        criterion = nn.BCEWithLogitsLoss()
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    before_metrics = evaluate_model(model, val_loader, criterion, device, threshold=args.threshold)
    print(f"Before training (Epoch 0): {before_metrics}")

    training_config: dict[str, Any] = {
        "device": device,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "unfreeze_layers": args.unfreeze_layers,
        "head_lr": args.head_lr,
        "encoder_lr": args.encoder_lr,
        "min_lr": args.min_lr,
        "scheduler": args.scheduler,
        "warmup_epochs": args.warmup_epochs,
        "use_pos_weight": args.use_pos_weight,
        "max_pos_weight": args.max_pos_weight,
        "pos_weight": pos_weight.tolist() if pos_weight is not None else None,
        "seed": args.seed,
    }
    history: list[dict[str, float]] = []
    best_score = -1.0
    best_metrics = before_metrics
    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for opt_x, sar_x, targets in train_loader:
            opt_x = opt_x.to(device, non_blocking=True)
            sar_x = sar_x.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(opt_x, sar_x)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            if args.grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            bs = int(targets.shape[0])
            running_loss += float(loss.item()) * bs
            seen += bs

        train_loss = running_loss / max(seen, 1)
        val_metrics = evaluate_model(model, val_loader, criterion, device, threshold=args.threshold)
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_metrics["micro_f1"])
        else:
            scheduler.step()

        current_head_lr = float(optimizer.param_groups[0]["lr"])
        epoch_record = {
            "epoch": float(epoch),
            "lr_head": current_head_lr,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch}/{args.epochs} | lr={current_head_lr:.2e} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | val_acc={val_metrics['label_accuracy']:.4f} | "
            f"val_micro_f1={val_metrics['micro_f1']:.4f} | val_map={val_metrics['map']:.4f}"
        )

        score = val_metrics["micro_f1"]
        if score >= best_score:
            best_score = score
            best_metrics = val_metrics
            unwrapped = model.module if hasattr(model, "module") else model
            vision_cfg = getattr(unwrapped.optical_encoder, "config", None)
            vision_cfg_dict = vision_cfg.to_dict() if hasattr(vision_cfg, "to_dict") else None
            payload = {
                "model_state_dict": {k: v.detach().cpu() for k, v in unwrapped.state_dict().items()},
                "clip_model_name": args.clip_model,
                "clip_vision_config": vision_cfg_dict,
                "class_names": class_names,
                "hidden_dim": unwrapped.hidden_dim,
                "dropout": unwrapped.dropout_rate,
                "threshold": args.threshold,
                "metrics": {
                    "before_val": before_metrics,
                    "after_val": best_metrics,
                    "history": history,
                },
                "training_config": training_config,
            }
            if not args.synthetic_smoke:
                torch.save(payload, args.checkpoint_path)

    if not args.synthetic_smoke:
        save_training_curve(history, before_metrics, best_metrics, args.curve_path)
        args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "checkpoint_path": _report_path(args.checkpoint_path),
            "curve_path": _report_path(args.curve_path),
            "num_classes": len(class_names),
            "class_names": class_names,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "training_config": training_config,
            "before_val": before_metrics,
            "after_val": best_metrics,
            "history": history,
        }
        args.metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved checkpoint to {args.checkpoint_path}")
        print(f"Saved curve to {args.curve_path}")
        print(f"Saved metrics to {args.metrics_path}")
    else:
        summary = {
            "num_classes": len(class_names),
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "training_config": training_config,
            "before_val": before_metrics,
            "after_val": best_metrics,
            "history": history,
        }
    return summary


if __name__ == "__main__":
    main()
